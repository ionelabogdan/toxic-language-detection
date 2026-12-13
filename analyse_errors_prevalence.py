

import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
import config as cfg
from analyse_results import MODELS, require, digest, bootstrap


REVIEW_SEED = 42
REVIEW_PER_STRATUM = 4
REVIEW_RNG_SEED = 42

ADJUSTED_BOOTSTRAP_ITERATIONS = 200000
PATTERNS = ('all_correct', 'transformer_correct_classical_error',
            'transformer_error_classical_correct', 'all_wrong')


def load_aligned(dataset, seed, data, data_hash):
    manifest_path = cfg.PREPARED_DIR / dataset / ('split_%s.csv' % seed)
    manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    require(manifest.sample_id.is_unique and set(manifest.sample_id) == set(data.index),
            'Invalid manifest: %s/%s' % (dataset, seed))
    test_ids = sorted(manifest.loc[manifest.split == 'test', 'sample_id'])
    test = data.loc[test_ids].copy()
    require(set(test.label) == {0, 1}, 'Both classes required')
    split_hash = digest(manifest_path)
    for model in MODELS:
        folder = cfg.RESULTS_DIR / dataset / model / ('seed_%s' % seed)
        meta = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
        sig = meta['signature']
        require(sig['dataset_sha256'] == data_hash and sig['split_sha256'] == split_hash,
                'Data signature mismatch: ' + str(folder))
        require(sig['dataset'] == dataset and sig['seed'] == seed and meta['model'] == model,
                'Run identity mismatch: ' + str(folder))
        p = pd.read_csv(folder / 'predictions.csv', dtype={'sample_id': str}, keep_default_na=False)
        require(p.sample_id.is_unique and set(p.sample_id) == set(test.index),
                'Prediction ID mismatch: ' + str(folder))
        p = p.set_index('sample_id').loc[test.index]
        require(np.array_equal(p.y_true, test.label) and np.array_equal(p.source, test.source),
                'Label/source mismatch: ' + str(folder))
        require(set(p.y_pred).issubset({0, 1}) and np.isfinite(p.score_toxic).all(),
                'Invalid prediction: ' + str(folder))
        test[model] = p.y_pred.astype(int)
    return test


def assign_patterns(test):
    lr = test.logistic_regression.eq(test.label)
    svm = test.linear_svm.eq(test.label)
    xlm = test.xlm_roberta.eq(test.label)
    return np.select([lr & svm & xlm, xlm & ~(lr & svm), ~xlm & (lr | svm)],
                     PATTERNS[:3], default=PATTERNS[3])


def safe_div(a, b):
    return a / b if b else 0.0


def prevalence_metrics(y, pred, prevalence):
    """Class-conditional rates held fixed; weighted confusion probabilities."""
    tpr = float(np.mean(pred[y == 1] == 1))
    tnr = float(np.mean(pred[y == 0] == 0))
    tp, fn = prevalence * tpr, prevalence * (1 - tpr)
    tn, fp = (1 - prevalence) * tnr, (1 - prevalence) * (1 - tnr)
    f1pos = safe_div(2 * tp, 2 * tp + fp + fn)
    f1neg = safe_div(2 * tn, 2 * tn + fp + fn)
    return dict(accuracy=tp + tn, precision_toxic=safe_div(tp, tp + fp),
                recall_toxic=tpr, specificity=tnr, balanced_accuracy=(tpr + tnr) / 2,
                f1_toxic=f1pos, f1_macro=(f1pos + f1neg) / 2)


def excel_safe(text):

    text = str(text)
    if text.lstrip().startswith(('=', '+', '-', '@')) or text.startswith(('\t', '\r', '\n')):
        return "'" + text
    return text


def main():
    audit = pd.read_csv(cfg.RESULTS_DIR / 'analysis_statistics' / 'audit_checks.csv')
    runs = pd.read_csv(cfg.RESULTS_DIR / 'analysis_statistics' / 'metrics_by_run.csv')
    expected = set(itertools.product(cfg.DATASETS, cfg.SEEDS, MODELS))
    require(len(audit) == len(expected) and set(map(tuple, audit[['dataset', 'seed', 'model']].values)) == expected
            and audit.status.eq('PASS').all(), 'Run analyse_results.py first; audit must pass.')
    require(len(runs) == len(expected) and set(map(tuple, runs[['dataset', 'seed', 'model']].values)) == expected,
            'Incomplete metrics table')
    n_comparisons = len(cfg.DATASETS) * len(cfg.SEEDS) * (len(MODELS) * (len(MODELS) - 1) // 2)
    family_alpha = 1 - cfg.CONFIDENCE_LEVEL
    tail = family_alpha / (2 * n_comparisons)
    rng = np.random.default_rng(cfg.STATISTICAL_SEED + 1)
    review_rng = np.random.default_rng(REVIEW_RNG_SEED)
    error_rows, pair_rows, prevalence_rows, adjusted_rows, review_rows = [], [], [], [], []
    for dataset in cfg.DATASETS:
        path = cfg.PREPARED_DIR / dataset / 'dataset.csv'
        data = pd.read_csv(path, usecols=['sample_id', 'source', 'label', 'text'],
                           dtype={'sample_id': str}, keep_default_na=False).set_index('sample_id')
        require(data.index.is_unique, 'Duplicate sample IDs')
        data_hash = digest(path)
        for seed in cfg.SEEDS:
            test = load_aligned(dataset, seed, data, data_hash)
            test['pattern'] = assign_patterns(test)
            y = test.label.to_numpy(dtype=int)
            preds = [test[m].to_numpy(dtype=int) for m in MODELS]
            point = runs[(runs.dataset == dataset) & (runs.seed == seed)].set_index('model').f1_macro

            for label in (0, 1):
                stratum = test[test.label == label]
                for pattern in PATTERNS:
                    group = stratum[stratum.pattern == pattern]
                    error_rows.append(dict(dataset=dataset, seed=seed, y_true=label, pattern=pattern,
                                           count=len(group), n_label=len(stratum), proportion=len(group) / len(stratum)))
                    if seed == REVIEW_SEED and pattern != 'all_correct':
                        n = min(REVIEW_PER_STRATUM, len(group))
                        indices = review_rng.choice(len(group), size=n, replace=False)
                        for sample_id, row in group.iloc[indices].iterrows():
                            review_rows.append(dict(dataset=dataset, seed=seed, sample_id=sample_id,
                                                    source=row.source, y_true=label, pattern=pattern,
                                                    logistic_regression=int(row.logistic_regression),
                                                    linear_svm=int(row.linear_svm), xlm_roberta=int(row.xlm_roberta),
                                                    text=excel_safe(row.text), category='', notes=''))
            for ma, mb in itertools.combinations(MODELS, 2):
                for label in (0, 1):
                    z = test[test.label == label]
                    ca, cb = z[ma].eq(label), z[mb].eq(label)
                    both_correct = int((ca & cb).sum())
                    only_a = int((ca & ~cb).sum())
                    only_b = int((~ca & cb).sum())
                    both_wrong = int((~ca & ~cb).sum())
                    require(both_correct + only_a + only_b + both_wrong == len(z), 'Invalid pair counts')
                    pair_rows.append(dict(dataset=dataset, seed=seed, y_true=label, model_a=ma, model_b=mb,
                                          n_label=len(z), both_correct=both_correct, only_a_correct=only_a,
                                          only_b_correct=only_b, both_wrong=both_wrong))


            boot = bootstrap(y, preds, rng, ADJUSTED_BOOTSTRAP_ITERATIONS)
            for i, j in itertools.combinations(range(len(MODELS)), 2):
                diff = boot[j] - boot[i]
                lo, hi = np.quantile(diff, [tail, 1 - tail])
                adjusted_rows.append(dict(dataset=dataset, seed=seed, model_a=MODELS[i], model_b=MODELS[j],
                                          delta_b_minus_a=point[MODELS[j]] - point[MODELS[i]],
                                          ci_lower=lo, ci_upper=hi, ci_level=1-family_alpha/n_comparisons,
                                          family_size=n_comparisons, bootstrap_iterations=ADJUSTED_BOOTSTRAP_ITERATIONS,
                                          adjusted_ci_excludes_zero=bool(lo > 0 or hi < 0)))

            if dataset == 'jigsaw':
                for model, pred in zip(MODELS, preds):
                    observed = float(np.mean(y))
                    for prev in cfg.PREVALENCE_LEVELS:
                        require(0 < prev < 1, 'Invalid hypothetical prevalence')
                        prevalence_rows.append(dict(dataset=dataset, seed=seed, model=model,
                                                    prevalence=float(prev), observed_prevalence=observed,
                                                    **prevalence_metrics(y, pred, float(prev))))

                    require(np.isclose(prevalence_metrics(y, pred, observed)['f1_macro'], point[model]),
                            'Prevalence metric check failed')
            print('PASS error/prevalence analysis:', dataset, seed, flush=True)
    errors = pd.DataFrame(error_rows)
    require(errors.groupby(['dataset', 'seed', 'y_true']).count()['pattern'].eq(len(PATTERNS)).all(),
            'Missing pattern rows')
    require(np.allclose(errors.groupby(['dataset', 'seed', 'y_true']).proportion.sum(), 1), 'Pattern totals invalid')
    prev = pd.DataFrame(prevalence_rows)
    prev_metrics = ['accuracy', 'precision_toxic', 'recall_toxic', 'specificity', 'balanced_accuracy', 'f1_toxic', 'f1_macro']
    prev_summary = prev.groupby(['dataset', 'model', 'prevalence'])[prev_metrics].agg(['mean', 'std'])
    prev_summary.columns = ['_'.join(c) for c in prev_summary.columns]
    review = pd.DataFrame(review_rows)
    adjusted = pd.DataFrame(adjusted_rows)
    require(len(adjusted) == n_comparisons, 'Incomplete adjusted intervals')
    out = cfg.RESULTS_DIR / 'analysis_errors_prevalence'
    out.mkdir(exist_ok=True)
    review_path = out / 'error_review_sample.csv'

    if review_path.exists():
        raise FileExistsError('Archive error_review_sample.csv before rerunning; manual annotations are protected.')
    frames = {'error_patterns_by_run': errors, 'pairwise_error_counts': pd.DataFrame(pair_rows),
              'error_review_sample': review, 'prevalence_by_run': prev,
              'prevalence_summary': prev_summary.reset_index(), 'paired_bootstrap_adjusted': adjusted}
    for name, frame in frames.items():
        frame.to_csv(out / (name + '.csv'), index=False, encoding='utf-8-sig' if name == 'error_review_sample' else 'utf-8')
    notes = {'review_seed': REVIEW_SEED, 'review_rng_seed': REVIEW_RNG_SEED,
             'max_examples_per_dataset_label_pattern': REVIEW_PER_STRATUM,
             'review_examples': len(review), 'unique_review_sample_ids': int(review.sample_id.nunique()),
             'note': 'Review sample is purposive stratified by error pattern and true label; not representative of error-type prevalence. Some IDs may recur across datasets. Manual category/notes deliberately blank. Formula-like text escaped for spreadsheet viewing.',
             'prevalence_assumption': 'Class-conditional TPR/TNR fixed; hypothetical evaluation prevalence only, not a training-imbalance experiment.',
             'adjustment': 'Approximate Bonferroni-adjusted percentile bootstrap intervals across all 27 contrasts; conditional on trained models and test samples, no independence assumed between contrasts.'}
    (out / 'analysis_notes.json').write_text(json.dumps(notes, indent=2), encoding='utf-8')
    print('Qualitative examples:', len(review))
    print('Adjusted intervals excluding zero:', int(adjusted.adjusted_ci_excludes_zero.sum()), '/', n_comparisons)
    print('ERROR AND PREVALENCE ANALYSIS COMPLETED SUCCESSFULLY')
    print('Output:', out)


if __name__ == '__main__':
    main()
