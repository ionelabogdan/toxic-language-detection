

import argparse
import json
import os
import subprocess
import sys
import time
import threading
from pathlib import Path
import pandas as pd
import numpy as np
import psutil
import config as cfg

MODELS = ('logistic_regression', 'linear_svm', 'xlm_roberta')
DATASETS = ('davidson', 'jigsaw', 'combined')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def worker(dataset, model, seed, threads, output):
    from train_classical import load_data
    from prepare_datasets import clean_classical, clean_transformer
    parts, signature = load_data(dataset, seed)
    folder = cfg.RESULTS_DIR / dataset / model / ('seed_%s' % seed)
    meta = read_json(folder / 'metrics.json')
    for key, value in signature.items():
        if meta['signature'][key] != value:
            raise ValueError('Data signature mismatch: ' + key)
    original = read_json(folder / 'benchmark.json')
    ids = original['sample_ids']
    subset = parts['test'].set_index('sample_id').loc[ids]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate benchmark IDs')
    texts = subset.text.tolist()
    del parts, subset
    import gc
    gc.collect()
    proc = psutil.Process()
    baseline = proc.memory_info().rss
    if model == 'xlm_roberta':
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        torch.set_num_threads(threads)
        tokenizer = AutoTokenizer.from_pretrained(str(folder / 'model'), local_files_only=True)
        net = AutoModelForSequenceClassification.from_pretrained(str(folder / 'model'), local_files_only=True).to('cpu').float().eval()
        def predict():
            outputs = []
            with torch.inference_mode():
                for i in range(0, len(texts), cfg.EVAL_BATCH_SIZE):
                    batch = [clean_transformer(t) for t in texts[i:i+cfg.EVAL_BATCH_SIZE]]
                    encoded = tokenizer(batch, padding=True, truncation=True, max_length=cfg.MAX_LENGTH, return_tensors='pt')
                    outputs.extend(net(**encoded).logits.argmax(dim=-1).tolist())
            return outputs
    else:
        import joblib
        obj = joblib.load(folder / 'model.joblib')
        def predict():
            return obj['classifier'].predict(obj['vectorizer'].transform([clean_classical(t) for t in texts]))
    from threadpoolctl import threadpool_limits
    peak = [proc.memory_info().rss]
    stop = threading.Event()
    def monitor():
        while not stop.wait(0.005):
            peak[0] = max(peak[0], proc.memory_info().rss)
    with threadpool_limits(limits=threads):
        warm = predict()
        if len(warm) != len(texts):
            raise ValueError('Prediction count mismatch')
        peak[0] = proc.memory_info().rss
        timer = threading.Thread(target=monitor, daemon=True)
        timer.start()
        times = []
        try:
            for _ in range(cfg.BENCHMARK_REPETITIONS):
                start = time.perf_counter()
                pred = predict()
                times.append(time.perf_counter() - start)
                if len(pred) != len(texts):
                    raise ValueError('Prediction count mismatch')
        finally:
            stop.set(); timer.join()
        peak[0] = max(peak[0], proc.memory_info().rss)
    median = float(np.median(times))
    result = dict(dataset=dataset, model=model, seed=seed, device='CPU', threads=threads,
                  samples=len(texts), repetitions=len(times), inference_seconds=times,
                  median_seconds=median, comments_per_second=len(texts)/median,
                  peak_process_rss_bytes=peak[0], baseline_process_rss_bytes=baseline,
                  includes_preprocessing=True, sample_ids=ids,
                  batch_size=cfg.EVAL_BATCH_SIZE if model=='xlm_roberta' else len(texts),
                  precision='FP32' if model=='xlm_roberta' else 'native sklearn dtype')
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(dataset, model, 'CPU comments/s:', round(result['comments_per_second'], 2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker', nargs=3)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--output')
    args = p.parse_args()
    if args.threads < 1:
        p.error('threads must be positive')
    if args.worker:
        d,m,s = args.worker
        worker(d,m,int(s),args.threads,Path(args.output)); return
    out = cfg.RESULTS_DIR / 'analysis_computational'
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in DATASETS:
        for s in cfg.SEEDS:
            common = None
            for m in MODELS:
                folder = cfg.RESULTS_DIR / d / m / ('seed_%s' % s)
                met = read_json(folder/'metrics.json'); b = read_json(folder/'benchmark.json')
                if common is None: common = b['sample_ids']
                if common != b['sample_ids']: raise ValueError('Benchmark sample mismatch')
                rows.append(dict(dataset=d, seed=s, model=m, device=b['device'], samples=b['samples'],
                    training_seconds=met.get('selected_training_seconds',met.get('training_seconds')),
                    median_inference_seconds=b['median_seconds'], comments_per_second=b['comments_per_second'],
                    model_size_bytes=met['model_size_bytes'],
                    training_gpu_peak_allocated_bytes=met.get('training_peak_gpu_allocated_bytes'),
                    training_gpu_peak_reserved_bytes=met.get('training_peak_gpu_reserved_bytes')))
    df = pd.DataFrame(rows)
    df.to_csv(out/'native_benchmark_by_run.csv',index=False)
    df.groupby(['dataset','model','device']).agg({c:['mean','std'] for c in ['training_seconds','median_inference_seconds','comments_per_second','model_size_bytes','training_gpu_peak_allocated_bytes','training_gpu_peak_reserved_bytes']}).to_csv(out/'native_benchmark_summary.csv')
    env = os.environ.copy()
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[key]=str(args.threads)
    cpu = []
    for d in DATASETS:
        for m in MODELS:
            path = out / ('cpu_%s_%s_42.json' % (d,m))
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker',d,m,'42','--threads',str(args.threads),'--output',str(path)],env=env,check=True)
            b = read_json(path)
            cpu.append({k:v for k,v in b.items() if k not in ('sample_ids','inference_seconds')})
    pd.DataFrame(cpu).to_csv(out/'common_cpu_benchmark.csv',index=False)
    (out/'benchmark_notes.json').write_text(json.dumps(dict(cpu_seed=42,cpu_threads=args.threads,notes=[
        'Native benchmarks use original devices and all three seeds; CPU comparison uses seed 42 only.',
        'Common CPU tests include preprocessing and exclude model loading, with one warmup and three timed repeats.',
        'Peak RSS is sampled whole-process resident memory during inference, including runtime and loaded model, not training memory or model-only memory.',
        'GPU training memory is PyTorch allocator memory; not directly comparable to CPU process RSS.',
        'Native training time for classical models is selected TF-IDF fit plus selected classifier fit, not full grid search.'
    ]),indent=2),encoding='utf-8')
    print('COMPUTATIONAL BENCHMARK COMPLETED SUCCESSFULLY',flush=True)

if __name__ == '__main__':
    main()
