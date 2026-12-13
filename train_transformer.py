

import argparse
import gc
import json
import os
import platform
import shutil
import tempfile
import time
from pathlib import Path

import config as cfg

os.environ['HF_HOME'] = str(cfg.CACHE_DIR / 'huggingface')
os.environ['HF_HUB_CACHE'] = str(cfg.CACHE_DIR / 'huggingface' / 'hub')
os.environ['HF_DATASETS_CACHE'] = str(cfg.CACHE_DIR / 'huggingface' / 'datasets')
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import numpy as np
import pandas as pd
import torch
import transformers
import datasets
import accelerate
from datasets import Dataset
from transformers import (AutoConfig, AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, Trainer, TrainingArguments,
                          EarlyStoppingCallback, set_seed)
from transformers.trainer_utils import get_last_checkpoint
from train_classical import load_data, digest, metrics, write_json
from prepare_datasets import clean_transformer

MODEL_KEY = 'xlm_roberta'


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.model_accepts_loss_kwargs = False

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs['labels']
        outputs = model(**{k: v for k, v in inputs.items() if k != 'labels'})
        logits = outputs.logits.float()
        loss = torch.nn.functional.cross_entropy(
            logits, labels, weight=self.class_weights.to(logits.device))
        return (loss, outputs) if return_outputs else loss


def prediction_metrics(eval_pred):
    logits, y = eval_pred
    scores = torch.softmax(torch.as_tensor(logits).float(), dim=-1)[:, 1].numpy()
    return metrics(y, np.argmax(logits, axis=1), scores)


def encode(frame, tokenizer):
    ds = Dataset.from_dict({'text': frame.text_xlm.tolist(),
                            'labels': frame.label.astype(int).tolist()})
    return ds.map(lambda batch: tokenizer(batch['text'], truncation=True,
                                           max_length=cfg.MAX_LENGTH),
                  batched=True, remove_columns=['text'], load_from_cache_file=False)


def longest(frame, per_class):

    return pd.concat([frame.loc[frame.label == k].assign(
        _length=lambda x: x.text_xlm.str.len()).nlargest(per_class, '_length')
        for k in (0, 1)], ignore_index=True)


def model_revision():

    lock = cfg.CACHE_DIR / 'xlm_roberta_revision.json'
    if lock.exists():
        saved = json.loads(lock.read_text(encoding='utf-8'))
        if saved['model_name'] != cfg.MODEL_NAME:
            raise ValueError('Model revision lock does not match config.')
        return saved['revision']
    conf = AutoConfig.from_pretrained(cfg.MODEL_NAME)
    revision = getattr(conf, '_commit_hash', None)
    if not revision:
        raise RuntimeError('Could not resolve immutable model revision.')
    write_json(lock, {'model_name': cfg.MODEL_NAME, 'revision': revision})
    return revision


def arguments(out, seed, pilot):
    return TrainingArguments(
        output_dir=str(out), seed=seed, data_seed=None,
        learning_rate=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY,
        num_train_epochs=cfg.NUM_EPOCHS,
        per_device_train_batch_size=cfg.TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=cfg.EVAL_BATCH_SIZE,
        gradient_accumulation_steps=cfg.GRADIENT_ACCUMULATION_STEPS,
        fp16=cfg.USE_FP16, optim='adamw_torch',
        lr_scheduler_type='linear', warmup_steps=0,
        eval_strategy='no' if pilot else 'epoch',
        save_strategy='no' if pilot else 'epoch',
        load_best_model_at_end=not pilot,
        metric_for_best_model=None if pilot else cfg.PRIMARY_METRIC,
        greater_is_better=True, save_total_limit=cfg.SAVE_TOTAL_LIMIT,
        max_steps=8 if pilot else -1, logging_steps=1 if pilot else 100,
        eval_accumulation_steps=32, dataloader_num_workers=0,
        report_to='none', save_safetensors=True,
        overwrite_output_dir=False,
    )


def benchmark(model, tokenizer, frame):
    subset = frame.sample(n=min(cfg.BENCHMARK_SAMPLE_SIZE, len(frame)),
                          random_state=cfg.BENCHMARK_SEED)
    model.eval()
    device = next(model.parameters()).device
    def predict():
        with torch.inference_mode():
            for i in range(0, len(subset), cfg.EVAL_BATCH_SIZE):
                texts = subset.text.iloc[i:i+cfg.EVAL_BATCH_SIZE].map(clean_transformer).tolist()
                encoded = tokenizer(texts, padding=True, truncation=True,
                                    max_length=cfg.MAX_LENGTH, return_tensors='pt')
                encoded = {k: v.to(device) for k, v in encoded.items()}
                with torch.autocast(device_type='cuda', dtype=torch.float16,
                                    enabled=cfg.USE_FP16):
                    pred = model(**encoded).logits.argmax(dim=-1)
                pred.cpu()
        torch.cuda.synchronize()
    predict()
    times = []
    for _ in range(cfg.BENCHMARK_REPETITIONS):
        start = time.perf_counter()
        predict()
        times.append(time.perf_counter()-start)
    median = float(np.median(times))
    return dict(device='GPU', gpu=torch.cuda.get_device_name(0), samples=len(subset),
                repetitions=len(times), inference_seconds=times, median_seconds=median,
                comments_per_second=len(subset)/median, includes_preprocessing=True,
                batch_size=cfg.EVAL_BATCH_SIZE, fp16=cfg.USE_FP16,
                sample_ids=subset.sample_id.tolist())


def run(dataset, seed, revision, pilot=False, resume=False, skip_existing=False):
    parts, hashes = load_data(dataset, seed)
    train, val, test = (parts[k] for k in ('train', 'validation', 'test'))
    signature = dict(**hashes, script_sha256=digest(Path(__file__)),
                     config_sha256=digest(Path(cfg.__file__)),
                     data_loader_sha256=digest(Path(__file__).with_name('train_classical.py')),
                     preprocessing_sha256=digest(Path(__file__).with_name('prepare_datasets.py')),
                     model_name=cfg.MODEL_NAME, model_revision=revision, dataset=dataset,
                     seed=seed, python=platform.python_version(), torch=torch.__version__,
                     transformers=transformers.__version__, datasets=datasets.__version__,
                     accelerate=accelerate.__version__, gpu=torch.cuda.get_device_name(0))
    target = cfg.RESULTS_DIR / dataset / MODEL_KEY / ('seed_%s' % seed)
    if not pilot and target.exists():
        if not skip_existing:
            raise FileExistsError('%s exists; use --skip-existing' % target)
        old = json.loads((target/'metrics.json').read_text(encoding='utf-8'))
        if old['signature'] != signature or old['model'] != MODEL_KEY:
            raise ValueError('Existing results do not match current inputs.')
        for name in ('predictions.csv', 'benchmark.json', 'training_history.csv',
                     'model/config.json', 'model/model.safetensors'):
            if not (target/name).is_file():
                raise ValueError('Incomplete existing results: %s' % (target/name))
        print('SKIP verified:', target, flush=True)
        return
    if pilot:
        out = Path(tempfile.mkdtemp(prefix='pilot_', dir=str(cfg.CHECKPOINTS_DIR)))
    else:
        out = cfg.CHECKPOINTS_DIR / dataset / MODEL_KEY / ('seed_%s' % seed)
        out.mkdir(parents=True, exist_ok=True)
    sig_path = out/'signature.json'
    checkpoint = None
    if sig_path.exists():
        if json.loads(sig_path.read_text(encoding='utf-8')) != signature:
            raise ValueError('Checkpoint signature mismatch: %s' % out)
        checkpoint = get_last_checkpoint(str(out))
        if not resume or checkpoint is None:
            raise RuntimeError('Existing unfinished run: %s. Use --resume only with a valid checkpoint; otherwise archive this folder first.' % out)
    elif any(out.iterdir()):
        raise RuntimeError('Unrecognized checkpoint directory: %s' % out)
    else:
        write_json(sig_path, signature)

    counts = [int((train.label == k).sum()) for k in (0, 1)]
    weights = [len(train)/(2*n) for n in counts] if cfg.USE_WEIGHTED_LOSS else [1., 1.]
    print('START', dataset, seed, 'PILOT' if pilot else 'FULL', 'weights:', weights,
          'checkpoint:', checkpoint, flush=True)
    if pilot:
        train = longest(train, 64)
        val = longest(val, 16)
    tokenizer = AutoTokenizer.from_pretrained(cfg.MODEL_NAME, revision=revision, use_fast=True)
    start = time.perf_counter()
    train_ds, val_ds = encode(train, tokenizer), encode(val, tokenizer)
    tokenization_seconds = time.perf_counter()-start
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.MODEL_NAME, revision=revision, num_labels=2,
        id2label={0:'Non-toxic', 1:'Toxic'}, label2id={'Non-toxic':0,'Toxic':1})
    trainer = WeightedTrainer(model=model, args=arguments(out, seed, pilot),
        train_dataset=train_ds, eval_dataset=val_ds, processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=prediction_metrics,
        class_weights=torch.tensor(weights, dtype=torch.float32),
        callbacks=[] if pilot else [EarlyStoppingCallback(early_stopping_patience=cfg.EARLY_STOPPING_PATIENCE)])
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    train_output = trainer.train(resume_from_checkpoint=checkpoint)
    torch.cuda.synchronize()
    training_seconds = time.perf_counter()-start
    training_peak_allocated = torch.cuda.max_memory_allocated()
    training_peak_reserved = torch.cuda.max_memory_reserved()
    validation = trainer.evaluate()
    if pilot:
        report = dict(signature=signature, steps=trainer.state.global_step,
                      training_seconds=training_seconds, peak_gpu_allocated_bytes=training_peak_allocated,
                      peak_gpu_reserved_bytes=training_peak_reserved,
                      validation_peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
                      validation=validation)
        write_json(cfg.RESULTS_DIR/'transformer_pilot.json', report)
        print('PILOT GPU peak reserved MiB:', round(report['validation_peak_gpu_reserved_bytes']/1024**2), flush=True)
        print('TRANSFORMER PILOT COMPLETED SUCCESSFULLY', flush=True)
        del trainer, model
        gc.collect(); torch.cuda.empty_cache()
        shutil.rmtree(out)
        return
    if not trainer.state.best_model_checkpoint or trainer.state.best_metric is None:
        raise RuntimeError('Missing best validation checkpoint.')

    test_ds = encode(test, tokenizer)
    torch.cuda.synchronize(); start = time.perf_counter()
    pred_out = trainer.predict(test_ds)
    torch.cuda.synchronize(); test_seconds = time.perf_counter()-start
    logits = pred_out.predictions
    y = np.asarray(pred_out.label_ids)
    if not np.array_equal(y, test.label.to_numpy()):
        raise ValueError('Test labels/order mismatch.')
    pred = np.argmax(logits, axis=1)
    scores = torch.softmax(torch.as_tensor(logits).float(), dim=1)[:,1].numpy()
    result = metrics(y, pred, scores)
    result.update(dict(signature=signature, model=MODEL_KEY,
        validation_f1_macro=float(trainer.state.best_metric), n_train=len(train),
        n_validation=len(val), n_test=len(test), class_weights={str(k):weights[k] for k in (0,1)},
        train_class_counts={str(k):counts[k] for k in (0,1)},
        tokenization_seconds=tokenization_seconds,
        training_invocation_seconds=training_seconds,
        training_seconds=None if checkpoint else training_seconds,
        resumed=bool(checkpoint), best_checkpoint=str(trainer.state.best_model_checkpoint),
        completed_epochs=float(trainer.state.epoch), global_step=trainer.state.global_step,
        training_peak_gpu_allocated_bytes=training_peak_allocated,
        training_peak_gpu_reserved_bytes=training_peak_reserved,
        test_prediction_and_score_seconds=test_seconds,
        training_args=trainer.args.to_dict()))
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix='run_tmp_', dir=str(target.parent)))
    try:
        pd.DataFrame({'sample_id':test.sample_id, 'source':test.source, 'y_true':y,
                      'y_pred':pred, 'score_toxic':scores}).to_csv(temp/'predictions.csv', index=False)
        pd.DataFrame(trainer.state.log_history).to_csv(temp/'training_history.csv', index=False)
        trainer.save_model(str(temp/'model'))
        tokenizer.save_pretrained(str(temp/'model'))
        result['model_size_bytes'] = sum(p.stat().st_size for p in (temp/'model').rglob('*') if p.is_file())

        del trainer
        gc.collect(); torch.cuda.empty_cache()
        write_json(temp/'benchmark.json', benchmark(model, tokenizer, test))
        write_json(temp/'metrics.json', result)
        if target.exists():
            raise FileExistsError(target)
        temp.rename(target)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    print('COMPLETED', dataset, seed, MODEL_KEY, 'test Macro-F1=', round(result['f1_macro'],6), flush=True)
    del model
    gc.collect(); torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=list(cfg.DATASETS)+['all'], required=True)
    parser.add_argument('--seed', choices=[str(s) for s in cfg.SEEDS]+['all'], required=True)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--skip-existing', action='store_true')
    args = parser.parse_args()
    cfg.validate_config()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Do not start CPU training.')
    if args.pilot and (args.dataset == 'all' or args.seed == 'all' or args.resume or args.skip_existing):
        parser.error('Pilot requires one dataset and one seed, without resume/skip.')
    print('Python:', platform.python_version(), 'Torch:', torch.__version__,
          'Transformers:', transformers.__version__, 'GPU:', torch.cuda.get_device_name(0), flush=True)
    revision = model_revision()
    ds = cfg.DATASETS if args.dataset == 'all' else (args.dataset,)
    seeds = cfg.SEEDS if args.seed == 'all' else (int(args.seed),)
    for seed in seeds:
        for dataset in ds:
            run(dataset, seed, revision, args.pilot, args.resume, args.skip_existing)
    if not args.pilot:
        print('TRANSFORMER EXPERIMENTS COMPLETED SUCCESSFULLY', flush=True)


if __name__ == '__main__':
    main()
