"""Audit and statistical analysis of saved predictions. Python 3.8 compatible.
Run from the project root: python analyse_results.py
No model training, no modifications to prepared data or saved runs.
"""
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
                             recall_score, f1_score, average_precision_score, confusion_matrix)
import config as cfg

MODELS = ('logistic_regression', 'linear_svm', 'xlm_roberta')
METRICS = ('accuracy', 'balanced_accuracy', 'precision_toxic', 'recall_toxic',
           'f1_toxic', 'f1_macro', 'average_precision')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def calculate(y, p, s):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y,p), balanced_accuracy=balanced_accuracy_score(y,p),
                precision_toxic=precision_score(y,p,zero_division=0),
                recall_toxic=recall_score(y,p,zero_division=0),
                f1_toxic=f1_score(y,p,zero_division=0),
                f1_macro=f1_score(y,p,average='macro',zero_division=0),
                average_precision=average_precision_score(y,s), tn=tn, fp=fp, fn=fn, tp=tp)


def macro(tn, fp, fn, tp):
    return (2*tn / np.maximum(2*tn+fp+fn,1) + 2*tp / np.maximum(2*tp+fp+fn,1))/2


def bootstrap(y, preds, rng, n):



    code = sum((p.astype(int) << i) for i,p in enumerate(preds))
    k = 2 ** len(preds)
    counts = []
    for label in (0,1):
        c = np.bincount(code[y==label], minlength=k)
        counts.append(rng.multinomial(int(c.sum()), c/c.sum(), size=n))
    result = []
    for i in range(len(preds)):
        pos = (np.arange(k) & (1 << i)) != 0
        tn = counts[0][:,~pos].sum(axis=1)
        fp = counts[0][:,pos].sum(axis=1)
        fn = counts[1][:,~pos].sum(axis=1)
        tp = counts[1][:,pos].sum(axis=1)
        result.append(macro(tn,fp,fn,tp))
    return result


def main():
    rows, intervals, comparisons, checks = [], [], [], []
    rng = np.random.default_rng(cfg.STATISTICAL_SEED)
    alpha = (1-cfg.CONFIDENCE_LEVEL)/2
    for dataset in cfg.DATASETS:
        base = cfg.PREPARED_DIR / dataset
        data_path = base / 'dataset.csv'
        data_hash = digest(data_path)
        data = pd.read_csv(data_path, usecols=['sample_id','label','source'], dtype={'sample_id':str})
        require(data.sample_id.is_unique, 'Duplicate dataset IDs: '+dataset)
        for seed in cfg.SEEDS:
            split_path = base / ('split_%s.csv' % seed)
            split = pd.read_csv(split_path, dtype=str)
            require(split.sample_id.is_unique and set(split.sample_id)==set(data.sample_id), 'Invalid manifest')
            require(set(split.split)=={'train','validation','test'}, 'Invalid split names')
            merged = split.merge(data,on='sample_id',validate='one_to_one')
            test = merged[merged.split=='test'].set_index('sample_id').sort_index()
            train = merged[merged.split=='train']
            y = test.label.to_numpy()
            require(set(y)=={0,1}, 'Invalid test labels')
            split_hash = digest(split_path)
            predictions, point, benchmark_ids = [], [], None
            for model in MODELS:
                key = '%s/%s/seed_%s' % (dataset,model,seed)
                folder = cfg.RESULTS_DIR / key
                m = read_json(folder/'metrics.json')
                b = read_json(folder/'benchmark.json')
                p = pd.read_csv(folder/'predictions.csv', dtype={'sample_id':str})
                sig = m['signature']
                require(sig['dataset_sha256']==data_hash and sig['split_sha256']==split_hash, key+' hash mismatch')
                require(sig['dataset']==dataset and sig['seed']==seed and m['model']==model, key+' run mismatch')
                require(p.sample_id.is_unique and set(p.sample_id)==set(test.index), key+' prediction ID mismatch')
                p = p.set_index('sample_id').loc[test.index]
                require(np.array_equal(p.y_true,y) and np.array_equal(p.source,test.source), key+' label/source mismatch')
                require(set(p.y_pred).issubset({0,1}) and np.isfinite(p.score_toxic).all(), key+' invalid predictions')
                require(m['n_train']==len(train) and m['n_validation']==sum(merged.split=='validation') and m['n_test']==len(test),key+' split size mismatch')
                for label in (0,1):
                    require(np.isclose(m['class_weights'][str(label)],len(train)/(2*sum(train.label==label))),key+' weight mismatch')
                calc = calculate(y,p.y_pred,p.score_toxic)
                for metric,value in calc.items():
                    require(np.isclose(m[metric],value,atol=1e-7,rtol=1e-7),key+' metric mismatch: '+metric)
                ids = b['sample_ids']
                require(len(ids)==b['samples']==min(cfg.BENCHMARK_SAMPLE_SIZE,len(test)) and len(set(ids))==len(ids) and set(ids).issubset(test.index),key+' benchmark IDs invalid')
                if benchmark_ids is None: benchmark_ids = ids
                require(ids==benchmark_ids,key+' benchmark sample mismatch')
                times = np.asarray(b['inference_seconds'])
                require(len(times)==b['repetitions']==cfg.BENCHMARK_REPETITIONS and np.isfinite(times).all() and (times>0).all(),key+' invalid benchmark times')
                require(np.isclose(np.median(times),b['median_seconds']) and np.isclose(len(ids)/np.median(times),b['comments_per_second']),key+' benchmark mismatch')
                if model!='xlm_roberta':
                    grid = pd.read_csv(folder/'validation_grid.csv')
                    require(set(grid.C)==set(cfg.C_VALUES) and len(grid)==len(cfg.C_VALUES),key+' invalid C grid')
                    require(np.isclose(grid.validation_f1_macro.max(),m['validation_f1_macro']) and np.isclose(grid.loc[grid.C==m['selected_C'],'validation_f1_macro'].iloc[0],grid.validation_f1_macro.max()),key+' selection mismatch')
                else:
                    hist = pd.read_csv(folder/'training_history.csv')
                    require(np.isclose(hist.eval_f1_macro.max(),m['validation_f1_macro']),key+' best validation mismatch')
                rows.append(dict(dataset=dataset,seed=seed,model=model,**calc,
                                 validation_f1_macro=m['validation_f1_macro'],selected_C=m.get('selected_C'),
                                 training_seconds=m.get('training_seconds',m.get('selected_training_seconds')),
                                 resumed=m.get('resumed',False),device=b['device'],
                                 inference_seconds=b['median_seconds'],comments_per_second=b['comments_per_second'],
                                 model_size_bytes=m['model_size_bytes'],gpu_peak_allocated_bytes=m.get('training_peak_gpu_allocated_bytes'),
                                 gpu_peak_reserved_bytes=m.get('training_peak_gpu_reserved_bytes')))
                predictions.append(p.y_pred.to_numpy(dtype=int)); point.append(calc['f1_macro'])
                checks.append(dict(dataset=dataset,seed=seed,model=model,status='PASS',n_test=len(test)))
                print('PASS',key,flush=True)
            boot = bootstrap(y,predictions,rng,cfg.BOOTSTRAP_ITERATIONS)
            for i,model in enumerate(MODELS):
                lo,hi = np.quantile(boot[i],[alpha,1-alpha])
                intervals.append(dict(dataset=dataset,seed=seed,model=model,f1_macro=point[i],ci_lower=lo,ci_upper=hi))
            for i,j in itertools.combinations(range(len(MODELS)),2):
                diff=boot[j]-boot[i]
                lo,hi=np.quantile(diff,[alpha,1-alpha])
                comparisons.append(dict(dataset=dataset,seed=seed,model_a=MODELS[i],model_b=MODELS[j],
                                        delta_b_minus_a=point[j]-point[i],ci_lower=lo,ci_upper=hi,
                                        nominal_ci_excludes_zero=bool(lo>0 or hi<0)))
    runs = pd.DataFrame(rows)
    summary = runs.groupby(['dataset','model'])[list(METRICS)].agg(['mean','std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    out = cfg.RESULTS_DIR / 'analysis_statistics'
    out.mkdir(exist_ok=True)
    for name,frame in [('audit_checks',pd.DataFrame(checks)),('metrics_by_run',runs),('metrics_summary',summary.reset_index()),('bootstrap_ci',pd.DataFrame(intervals)),('paired_bootstrap',pd.DataFrame(comparisons))]:
        frame.to_csv(out/(name+'.csv'),index=False)
    print(summary[['f1_macro_mean','f1_macro_std']].to_string())
    print('AUDIT AND STATISTICS COMPLETED SUCCESSFULLY:',len(checks),'runs')
    print('Output:',out)


if __name__=='__main__':
    main()
