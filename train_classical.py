
import argparse
import hashlib
import json
import platform
import sys
import time
import warnings
import shutil
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, confusion_matrix,
                             average_precision_score)
import config as cfg


def digest(path):
    with open(path, 'rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def load_data(dataset, seed):
    base = cfg.PREPARED_DIR / dataset
    data_path = base / 'dataset.csv'
    split_path = base / ('split_%s.csv' % seed)
    df = pd.read_csv(data_path, keep_default_na=False, dtype={'sample_id': str})
    manifest = pd.read_csv(split_path, keep_default_na=False, dtype=str)
    assert {'sample_id', 'label', 'source', 'text_lr', 'text_xlm', 'text'}.issubset(df.columns)
    assert df.sample_id.is_unique and manifest.sample_id.is_unique
    assert set(df.sample_id) == set(manifest.sample_id)
    assert set(manifest.split) == {'train', 'validation', 'test'}
    assert set(df.label) == {0, 1}
    for col in ('text', 'text_lr', 'text_xlm'):
        assert df[col].is_unique and df[col].str.strip().ne('').all(), col
    merged = manifest.merge(df, on='sample_id', validate='one_to_one', sort=False)
    parts = {p: merged.loc[merged.split == p].reset_index(drop=True)
             for p in ('train', 'validation', 'test')}
    audit = pd.read_csv(cfg.PREPARED_DIR / 'split_summary.csv')
    for p, frame in parts.items():
        expected = audit[(audit.dataset == dataset) & (audit.seed == seed) & (audit.split == p)]
        assert len(expected) == 1
        row = expected.iloc[0]
        assert len(frame) == row.total
        assert int((frame.label == 0).sum()) == row.non_toxic
        assert int((frame.label == 1).sum()) == row.toxic
        assert set(frame.label) == {0, 1}
    return parts, {'dataset_sha256': digest(data_path), 'split_sha256': digest(split_path)}


def make_model(name, c, seed):
    common = dict(C=c, class_weight=cfg.CLASS_WEIGHT, max_iter=cfg.MAX_ITER,
                  random_state=seed)
    if name == 'logistic_regression':
        return LogisticRegression(solver='lbfgs', penalty='l2', **common)
    if name == 'linear_svm':

        return LinearSVC(dual=False, penalty='l2', loss='squared_hinge', **common)
    raise ValueError(name)


def metrics(y, pred, scores):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=float(accuracy_score(y, pred)),
                balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                precision_toxic=float(precision_score(y, pred, zero_division=0)),
                recall_toxic=float(recall_score(y, pred, zero_division=0)),
                f1_toxic=float(f1_score(y, pred, zero_division=0)),
                f1_macro=float(f1_score(y, pred, average='macro', zero_division=0)),
                average_precision=float(average_precision_score(y, scores)),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def benchmark(vectorizer, model, frame):

    subset = frame.sample(n=min(cfg.BENCHMARK_SAMPLE_SIZE, len(frame)),
                          random_state=cfg.BENCHMARK_SEED)
    from prepare_datasets import clean_classical
    def predict():
        return model.predict(vectorizer.transform(subset.text.map(clean_classical)))
    predict()
    times = []
    for _ in range(cfg.BENCHMARK_REPETITIONS):
        start = time.perf_counter()
        predict()
        times.append(time.perf_counter() - start)
    median = float(np.median(times))
    return dict(device='CPU', samples=len(subset), repetitions=len(times),
                inference_seconds=times, median_seconds=median,
                comments_per_second=len(subset)/median,
                includes_preprocessing=True, sample_ids=subset.sample_id.tolist())


def run(dataset, seed, names, skip_existing=False):
    parts, hashes = load_data(dataset, seed)
    settings = cfg.TFIDF_SETTINGS[dataset]
    signature = dict(**hashes, script_sha256=digest(Path(__file__)),
                     config_sha256=digest(Path(cfg.__file__)), sklearn=sklearn.__version__,
                     python=platform.python_version(), seed=seed, dataset=dataset)
    pending = []
    for name in names:
        target = cfg.RESULTS_DIR / dataset / name / ('seed_%s' % seed)
        if target.exists():
            if not skip_existing:
                raise FileExistsError('%s exists; use --skip-existing to reuse verified outputs' % target)
            result = json.loads((target / 'metrics.json').read_text(encoding='utf-8'))
            if result['signature'] != signature or result['model'] != name:
                raise ValueError('Existing run differs from current inputs: %s' % target)
            for filename in ('predictions.csv', 'validation_grid.csv', 'model.joblib', 'benchmark.json'):
                if not (target / filename).is_file():
                    raise ValueError('Incomplete run: %s' % target)
            print('SKIP verified:', target, flush=True)
        else:
            pending.append((name, target))
    if not pending:
        return
    train, val, test = (parts[p] for p in ('train', 'validation', 'test'))
    vectorizer = TfidfVectorizer(ngram_range=cfg.NGRAM_RANGE, sublinear_tf=cfg.SUBLINEAR_TF,
                                norm=cfg.TFIDF_NORM, **settings)
    start = time.perf_counter()
    x_train = vectorizer.fit_transform(train.text_lr)
    tfidf_fit_seconds = time.perf_counter() - start
    x_val = vectorizer.transform(val.text_lr)
    x_test = vectorizer.transform(test.text_lr)
    print(dataset, seed, 'TF-IDF features:', x_train.shape[1], flush=True)
    for name, target in pending:
        grid = []
        best = None
        best_score = -1.0
        for c in cfg.C_VALUES:
            model = make_model(name, c, seed)
            start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                model.fit(x_train, train.label)
            fit_seconds = time.perf_counter() - start
            converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
            for w in caught:
                print('WARNING:', w.message, flush=True)
            score = float(f1_score(val.label, model.predict(x_val), average='macro'))
            grid.append(dict(C=c, validation_f1_macro=score, fit_seconds=fit_seconds,
                             converged=converged))
            print(dataset, seed, name, 'C=', c, 'validation Macro-F1=', round(score, 6),
                  'converged=', converged, flush=True)
            if not converged:
                raise RuntimeError('Non-converged candidate; inspect before continuing.')
            if score > best_score:
                best, best_score, best_c, best_fit = model, score, c, fit_seconds

        start = time.perf_counter()
        pred = best.predict(x_test)
        scores = best.decision_function(x_test)
        test_seconds = time.perf_counter() - start
        result = metrics(test.label, pred, scores)
        result.update(dict(signature=signature, model=name, selected_C=best_c,
                           validation_f1_macro=best_score, n_train=len(train),
                           n_validation=len(val), n_test=len(test),
                           tfidf_features=x_train.shape[1], tfidf_fit_seconds=tfidf_fit_seconds,
                           selected_classifier_fit_seconds=best_fit,
                           selected_training_seconds=tfidf_fit_seconds+best_fit,
                           total_classifier_grid_fit_seconds=sum(r['fit_seconds'] for r in grid),
                           test_prediction_and_score_seconds=test_seconds,
                           class_weights={str(k): len(train)/(2*int((train.label == k).sum())) for k in (0,1)}))
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = Path(tempfile.mkdtemp(prefix='run_tmp_', dir=str(target.parent)))
        try:
            pd.DataFrame(grid).to_csv(temp / 'validation_grid.csv', index=False)
            pd.DataFrame({'sample_id': test.sample_id, 'source': test.source,
                          'y_true': test.label, 'y_pred': pred,
                          'score_toxic': scores}).to_csv(temp / 'predictions.csv', index=False)
            joblib.dump({'vectorizer': vectorizer, 'classifier': best}, temp / 'model.joblib', compress=3)
            result['model_size_bytes'] = (temp / 'model.joblib').stat().st_size
            write_json(temp / 'benchmark.json', benchmark(vectorizer, best, test))
            write_json(temp / 'metrics.json', result)
            if target.exists():
                raise FileExistsError(target)
            temp.rename(target)
        finally:
            if temp.exists():
                shutil.rmtree(temp)
        print('COMPLETED', dataset, seed, name, 'test Macro-F1=', round(result['f1_macro'], 6), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=(*cfg.DATASETS, 'all'), required=True)
    parser.add_argument('--seed', choices=[str(s) for s in cfg.SEEDS]+['all'], required=True)
    parser.add_argument('--model', choices=(*cfg.CLASSICAL_MODELS, 'all'), default='all')
    parser.add_argument('--skip-existing', action='store_true')
    args = parser.parse_args()
    cfg.validate_config()
    datasets = cfg.DATASETS if args.dataset == 'all' else (args.dataset,)
    seeds = cfg.SEEDS if args.seed == 'all' else (int(args.seed),)
    names = cfg.CLASSICAL_MODELS if args.model == 'all' else (args.model,)
    for dataset in datasets:
        for seed in seeds:
            run(dataset, seed, names, args.skip_existing)
    print('CLASSICAL EXPERIMENTS COMPLETED SUCCESSFULLY', flush=True)


if __name__ == '__main__':
    main()
