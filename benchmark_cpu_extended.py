

import argparse
import csv
import gc
import hashlib
import importlib.metadata as md
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import config as cfg

MODELS = ('logistic_regression', 'linear_svm', 'xlm_roberta')
DATASETS = ('davidson', 'jigsaw', 'combined')
SEEDS = (42, 123, 2026)
THREADS = 4
BATCH = 8
SAMPLE_SIZE = 1000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path, obj):

    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def save_csv(path, rows):
    require(bool(rows), 'No rows to write')
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def folder(d, m, s):
    return cfg.RESULTS_DIR / d / m / ('seed_%s' % s)


def environment():
    versions = {}
    for package in ('numpy', 'pandas', 'scikit-learn', 'torch', 'transformers',
                    'datasets', 'accelerate', 'joblib', 'psutil', 'threadpoolctl'):
        try:
            versions[package] = md.version(package)
        except md.PackageNotFoundError:
            versions[package] = None
    info = dict(platform=platform.platform(), system=platform.system(),
                release=platform.release(), version=platform.version(),
                machine=platform.machine(), processor=platform.processor(),
                python=platform.python_version(), executable=sys.executable,
                logical_cpu_count=os.cpu_count(), packages=versions)
    if platform.system() == 'Windows':
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                    r'SOFTWARE\Microsoft\Windows NT\CurrentVersion') as key:
                for name in ('ProductName', 'EditionID', 'DisplayVersion', 'CurrentBuildNumber', 'UBR'):
                    try:
                        info[name] = winreg.QueryValueEx(key, name)[0]
                    except OSError:
                        pass
        except OSError:
            pass
        info['win32_ver'] = list(platform.win32_ver())
    return info


def preflight():
    import pandas as pd
    from train_classical import load_data
    require(tuple(cfg.SEEDS) == SEEDS and tuple(cfg.DATASETS) == DATASETS,
            'Unexpected datasets/seeds in config.py')
    require(cfg.EVAL_BATCH_SIZE == BATCH and cfg.MAX_LENGTH == 256 and
            cfg.BENCHMARK_SAMPLE_SIZE == SAMPLE_SIZE, 'Unexpected original configuration')
    rows = []
    for d in DATASETS:
        for s in SEEDS:
            parts, hashes = load_data(d, s)
            test = parts['test'].set_index('sample_id')
            common = None
            for m in MODELS:
                run = folder(d, m, s)
                meta = read_json(run / 'metrics.json')
                native = read_json(run / 'benchmark.json')
                sig = meta['signature']
                require(meta['model'] == m and sig['dataset'] == d and int(sig['seed']) == s,
                        'Incorrect run identity: %s' % run)
                require(all(sig[k] == v for k, v in hashes.items()), 'Data signature mismatch: %s' % run)
                ids = native['sample_ids']
                require(len(ids) == len(set(ids)) == SAMPLE_SIZE and native['samples'] == SAMPLE_SIZE,
                        'Invalid benchmark sample: %s' % run)
                require(set(ids).issubset(test.index), 'Benchmark IDs not in test partition: %s' % run)
                if common is None:
                    common = ids
                require(ids == common, 'Models have different ordered benchmark IDs: %s' % run)
                pred = pd.read_csv(run / 'predictions.csv', dtype={'sample_id': str}).set_index('sample_id')
                require(pred.index.is_unique and set(pred.index) == set(test.index), 'Invalid prediction IDs: %s' % run)
                require((pred.loc[test.index, 'y_true'].to_numpy() == test.label.to_numpy()).all(),
                        'Original prediction labels mismatch: %s' % run)
                require(pred.y_pred.isin([0, 1]).all(), 'Invalid original predictions: %s' % run)
                if m == 'xlm_roberta':
                    model = run / 'model'
                    require((model / 'config.json').is_file(), 'Missing model config: %s' % model)
                    require(any((model / name).is_file() for name in ('model.safetensors', 'pytorch_model.bin',
                             'model.safetensors.index.json', 'pytorch_model.bin.index.json')),
                            'Missing Transformer weights: %s' % model)
                    require(any((model / name).is_file() for name in ('tokenizer.json', 'sentencepiece.bpe.model')),
                            'Missing tokenizer: %s' % model)
                    require(native['device'] == 'GPU' and native['batch_size'] == BATCH,
                            'Unexpected original GPU benchmark metadata: %s' % run)
                else:
                    require((run / 'model.joblib').is_file(), 'Missing classical model: %s' % run)
                    require(native['device'] == 'CPU', 'Unexpected classical device: %s' % run)
                rows.append(dict(dataset=d, model=m, seed=s, native_device=native['device'],
                                 native_batch_size=native.get('batch_size'), native_fp16=native.get('fp16'),
                                 native_repetitions=native['repetitions'],
                                 completed_epochs=meta.get('completed_epochs'),
                                 best_checkpoint=meta.get('best_checkpoint'),
                                 dataset_sha256=hashes['dataset_sha256'], split_sha256=hashes['split_sha256'],
                                 config_hash_matches=(sig.get('config_sha256') == digest(Path(cfg.__file__))),
                                 benchmark_ids_sha256=hashlib.sha256(json.dumps(ids).encode('utf-8')).hexdigest()))
            del parts, test, pred
            print('AUDIT OK:', d, s, flush=True)
    return rows


def worker(d, m, s, repetitions, output):
    import numpy as np
    import pandas as pd
    import psutil
    from threadpoolctl import threadpool_limits
    from train_classical import load_data
    from prepare_datasets import clean_classical, clean_transformer
    run = folder(d, m, s)
    parts, hashes = load_data(d, s)
    sig = read_json(run / 'metrics.json')['signature']
    require(all(sig[k] == v for k, v in hashes.items()), 'Data signature mismatch')
    ids = read_json(run / 'benchmark.json')['sample_ids']
    require(len(ids) == len(set(ids)) == SAMPLE_SIZE, 'Unexpected benchmark IDs')
    subset = parts['test'].set_index('sample_id').loc[ids]
    texts = subset.text.tolist()
    reference = pd.read_csv(run / 'predictions.csv', dtype={'sample_id': str}).set_index('sample_id').loc[ids]
    require(np.array_equal(reference.y_true.to_numpy(), subset.label.to_numpy()), 'Labels mismatch')
    expected = reference.y_pred.to_numpy()
    del parts, subset, reference
    gc.collect()
    proc = psutil.Process()
    baseline = proc.memory_info().rss
    if m == 'xlm_roberta':
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        torch.set_num_threads(THREADS)
        torch.set_num_interop_threads(1)
        tok = AutoTokenizer.from_pretrained(str(run / 'model'), local_files_only=True)
        net = AutoModelForSequenceClassification.from_pretrained(str(run / 'model'), local_files_only=True).to('cpu').float().eval()
        def predict():
            result = []
            with torch.inference_mode():
                for i in range(0, len(texts), BATCH):
                    batch = [clean_transformer(t) for t in texts[i:i+BATCH]]
                    encoded = tok(batch, padding=True, truncation=True, max_length=cfg.MAX_LENGTH, return_tensors='pt')
                    result.extend(net(**encoded).logits.argmax(dim=-1).tolist())
            return result
    else:
        import joblib
        obj = joblib.load(run / 'model.joblib')
        require({'classifier', 'vectorizer'}.issubset(obj), 'Invalid model bundle')
        def predict():
            return obj['classifier'].predict(obj['vectorizer'].transform([clean_classical(t) for t in texts]))
    peak = [proc.memory_info().rss]
    stop = threading.Event()
    def monitor():
        while not stop.wait(0.005):
            peak[0] = max(peak[0], proc.memory_info().rss)
    with threadpool_limits(limits=THREADS):
        warm = np.asarray(predict())
        require(warm.shape == expected.shape and np.isin(warm, [0, 1]).all(), 'Invalid warm-up predictions')
        mismatch = int(np.count_nonzero(warm != expected))

        if m != 'xlm_roberta':
            require(mismatch == 0, 'Classical CPU predictions differ from original saved predictions')
        peak[0] = proc.memory_info().rss
        timer = threading.Thread(target=monitor, daemon=True)
        timer.start()
        times = []
        try:
            for i in range(repetitions):
                start = time.perf_counter()
                pred = predict()
                elapsed = time.perf_counter() - start
                require(math.isfinite(elapsed) and elapsed > 0, 'Invalid timing')
                require(np.array_equal(np.asarray(pred), warm), 'Predictions changed between CPU repeats')
                times.append(elapsed)
                print('%s %s seed %s | repetition %s/%s: %.3f s' %
                      (d, m, s, i+1, repetitions, elapsed), flush=True)
        finally:
            stop.set()
            timer.join()
        peak[0] = max(peak[0], proc.memory_info().rss)
    median = statistics.median(times)
    save_json(output, dict(dataset=d, model=m, seed=s, device='CPU', threads=THREADS,
                samples=len(texts), repetitions=repetitions, warmups=1, inference_seconds=times,
                median_seconds=median, min_seconds=min(times), max_seconds=max(times),
                within_run_sd_seconds=statistics.stdev(times), comments_per_second=len(texts)/median,
                peak_process_rss_bytes=peak[0], baseline_process_rss_bytes=baseline,
                includes_preprocessing=True, sample_ids=ids,
                batch_size=BATCH if m == 'xlm_roberta' else len(texts),
                precision='FP32' if m == 'xlm_roberta' else 'native sklearn dtype',
                disagreements_with_original_predictions=mismatch,
                disagreement_ids=[sample_id for sample_id, flag in zip(ids, warm != expected) if flag]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-only', action='store_true', help='Audit files without loading models or running inference')
    p.add_argument('--repetitions', type=int, default=10)
    p.add_argument('--worker', nargs=4, metavar=('DATASET','MODEL','SEED','OUTPUT'), help=argparse.SUPPRESS)
    args = p.parse_args()
    require(args.repetitions >= 2, 'At least two timed repetitions required')
    if args.worker:
        d,m,s,out = args.worker
        worker(d,m,int(s),args.repetitions,Path(out))
        return
    info = environment()
    print(json.dumps(info, indent=2), flush=True)
    audit = preflight()
    stamp = time.strftime('%Y%m%d_%H%M%S')
    mode = 'audit' if args.check_only else 'cpu'
    output = cfg.RESULTS_DIR / 'revision_2' / 'computational' / (mode + '_' + stamp)
    output.mkdir(parents=True, exist_ok=False)
    save_json(output/'environment.json', info)
    save_csv(output/'original_run_audit.csv', audit)
    print('Audit saved:', output, flush=True)
    if args.check_only:
        print('PREFLIGHT COMPLETE: 27 original runs located; no models loaded.', flush=True)
        return
    env = os.environ.copy()
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[key] = str(THREADS)
    env['HF_HUB_OFFLINE'] = '1'
    env['TRANSFORMERS_OFFLINE'] = '1'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    save_json(output/'protocol.json', dict(datasets=DATASETS, models=MODELS, seeds=SEEDS,
             threads=THREADS, transformer_batch_size=BATCH, transformer_interop_threads=1,
             samples=SAMPLE_SIZE, repetitions=args.repetitions, warmups=1,
             rss_sampling_seconds=0.005, original_native_results_unchanged=True,
             note='CPU FP32 prediction differences from saved native predictions are recorded, not silently discarded.'))
    rows = []
    for d in DATASETS:
        for s in SEEDS:
            for m in MODELS:
                path = output / ('cpu_%s_%s_%s.json' % (d,m,s))
                subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()),
                                '--worker', d,m,str(s),str(path), '--repetitions',str(args.repetitions)],
                               env=env, check=True)
                b = read_json(path)
                rows.append({k:v for k,v in b.items() if k not in ('sample_ids','inference_seconds','disagreement_ids')})
    require(len(rows) == 27, 'Expected 27 complete runs')
    save_csv(output/'common_cpu_benchmark_by_run.csv', rows)
    summary = []
    for d in DATASETS:
        for m in MODELS:
            group = [r for r in rows if r['dataset']==d and r['model']==m]
            require(len(group)==3, 'Expected three model seeds')
            r = dict(dataset=d, model=m, seeds=3, repetitions=args.repetitions)
            for k in ('median_seconds','comments_per_second','peak_process_rss_bytes'):
                vals = [x[k] for x in group]
                r[k+'_mean'] = statistics.mean(vals)
                r[k+'_sd'] = statistics.stdev(vals)
            r['peak_process_rss_mib_mean'] = r['peak_process_rss_bytes_mean']/2**20
            r['peak_process_rss_mib_sd'] = r['peak_process_rss_bytes_sd']/2**20
            r['disagreements_with_original_predictions_total'] = sum(x['disagreements_with_original_predictions'] for x in group)
            summary.append(r)
    save_csv(output/'common_cpu_benchmark_summary.csv', summary)
    print('EXTENDED CPU BENCHMARK COMPLETE:', output, flush=True)


if __name__ == '__main__':
    main()
