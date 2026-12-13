

import argparse
import datetime
import itertools
import json
import re
from pathlib import Path
import importlib.metadata as md
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
import config as cfg
from prepare_datasets import clean_classical, clean_transformer
from train_classical import load_data, digest

MODELS = ('logistic_regression', 'linear_svm', 'xlm_roberta')
PATTERNS = ('transformer_correct_classical_error', 'transformer_error_classical_correct')
SEED = 42
EXPLAIN_SEEDS = (101, 202, 303)
N_FIT, N_TEST, TOP = 512, 128, 5
WIDTH, ALPHA = .25, 0.1


def require(ok, message):
    if not ok:
        raise ValueError(message)


def run_dir(d, m):
    return cfg.RESULTS_DIR / d / m / 'seed_42'


def read_json(p):
    return json.loads(p.read_text(encoding='utf-8'))


def preflight():
    path = cfg.RESULTS_DIR / 'analysis_errors_prevalence' / 'error_review_sample.csv'
    require(tuple(cfg.DATASETS)==('davidson','jigsaw','combined') and SEED in cfg.SEEDS, 'Unexpected experimental configuration')
    require(cfg.MAX_LENGTH==256 and cfg.EVAL_BATCH_SIZE==8 and cfg.USE_FP16, 'Unexpected Transformer configuration')
    sample = pd.read_csv(path, dtype={'sample_id': str}, keep_default_na=False)
    sample = sample[(sample.seed == SEED) & sample.pattern.isin(PATTERNS)].copy()
    require(len(sample) == 48 and not sample.duplicated(['dataset','sample_id']).any(), 'Expected 48 original complementary cases')
    require(sample.groupby(['dataset','y_true','pattern']).size().eq(4).all() and len(sample.groupby(['dataset','y_true','pattern'])) == 12, 'Invalid sample strata')
    cases = []; audit = []
    for d in cfg.DATASETS:
        parts, hashes = load_data(d, SEED)
        test = parts['test'].set_index('sample_id')
        rows = sample[sample.dataset == d]
        scores = {}
        require(set(rows.sample_id).issubset(test.index), 'Sample outside original test set')
        for m in MODELS:
            folder = run_dir(d,m)
            meta = read_json(folder / 'metrics.json')
            sig = meta['signature']
            require(meta['model'] == m and sig['dataset'] == d and sig['seed'] == SEED and all(sig[k] == v for k,v in hashes.items()), 'Run signature mismatch: '+str(folder))
            pred = pd.read_csv(folder/'predictions.csv', dtype={'sample_id':str}, keep_default_na=False).set_index('sample_id')
            require(pred.index.is_unique and set(pred.index) == set(test.index), 'Prediction ID mismatch')
            p = pred.loc[rows.sample_id]
            require(np.isfinite(p.score_toxic).all(), 'Invalid original scores')
            scores[m] = p.score_toxic.to_dict()
            audit.append(dict(dataset=d, model=m, seed=SEED, dataset_sha256=hashes['dataset_sha256'], split_sha256=hashes['split_sha256'], predictions_sha256=digest(folder/'predictions.csv'), metrics_sha256=digest(folder/'metrics.json')))
            require(np.array_equal(p.y_true, rows.y_true) and np.array_equal(p.source, rows.source) and np.array_equal(p.y_pred, rows[m]), 'Original sample prediction mismatch')
            require(np.array_equal(test.loc[rows.sample_id].label, rows.y_true), 'Reference label mismatch')
            if m == 'xlm_roberta':
                require((folder/'model'/'config.json').is_file() and any((folder/'model'/f).is_file() for f in ('model.safetensors','pytorch_model.bin','model.safetensors.index.json','pytorch_model.bin.index.json')), 'Missing Transformer model')
                native = read_json(folder/'benchmark.json')
                require(native['fp16'] is True and native['batch_size']==cfg.EVAL_BATCH_SIZE and native['device']=='GPU', 'Unexpected original inference settings')
            else:
                require((folder/'model.joblib').is_file(), 'Missing classical model')
        for row in rows.to_dict('records'):
            raw = test.loc[row['sample_id'],'text']

            require(clean_classical(raw) == test.loc[row['sample_id'],'text_lr'] and clean_transformer(raw) == test.loc[row['sample_id'],'text_xlm'], 'Preprocessing mismatch')
            xok = row['xlm_roberta'] == row['y_true']
            cok = [row[m] == row['y_true'] for m in MODELS[:2]]
            expected = PATTERNS[0] if xok and not all(cok) else PATTERNS[1] if not xok and any(cok) else None
            require(row['pattern'] == expected, 'Pattern mismatch')
            cases.append(dict({k:row[k] for k in ('dataset','seed','sample_id','source','y_true','pattern')+MODELS}, text=raw, saved_scores={m:float(scores[m][row['sample_id']]) for m in MODELS}))
        print('AUDIT OK:',d,flush=True)
    return cases, audit


def segments(text):

    return list(re.finditer(r'\S+', text))


def masks(n, seed):
    rng = np.random.default_rng(seed)

    if n <= 9:
        codes = np.arange(2**n - 1, dtype=np.int64)
        rng.shuffle(codes)
        x = np.vstack([np.ones((1,n),dtype=np.int8),
                       ((codes[:,None] >> np.arange(n)) & 1).astype(np.int8)])
        n_fit = len(x) if n < 3 else max(2, int(.8*len(x)))
        return x, n_fit
    rows = [np.ones(n,dtype=np.int8)]
    seen = {rows[0].tobytes()}
    while len(rows) < N_FIT+N_TEST+1:
        k = int(rng.integers(1,n+1))
        row = np.ones(n,dtype=np.int8)
        row[rng.choice(n,k,replace=False)] = 0
        key = row.tobytes()
        if key not in seen:
            rows.append(row); seen.add(key)
    return np.stack(rows), N_FIT+1


def perturb(text, spans, x):

    chunks = []; last = 0
    for s, keep in zip(spans,x):
        chunks.append(text[last:s.start()]); chunks.append(s.group() if keep else ' '); last = s.end()
    chunks.append(text[last:]); return ''.join(chunks)


def local_fit(x, y, n_fit):

    dist = 1 - np.sqrt(x.mean(axis=1))
    w = np.exp(-dist**2/(2*WIDTH**2))
    train = np.arange(n_fit)
    test = np.arange(n_fit,len(x))
    require(len({a.tobytes() for a in x})==len(x),'Duplicate masks')
    sd = float(np.std(y[train])); center = float(y[0]); scale = sd if sd > 1e-10 else 1.0
    z = (y-center)/scale
    reg = Ridge(alpha=ALPHA).fit(x[train],z[train],sample_weight=w[train]/w[train].mean())
    fitted = reg.predict(x)
    def score(ids):
        if len(ids)<2 or np.std(z[ids])<1e-10: return None
        return float(r2_score(z[ids],fitted[ids],sample_weight=w[ids]))
    return reg.coef_*scale, dict(train_r2=score(train), unseen_r2=score(test), unseen_masks=len(test), unique_fit_masks=n_fit, original_surrogate_abs_error=float(abs(fitted[0])*scale), local_margin_sd=sd)


def top_signed(coef):
    order = np.argsort(-np.abs(coef),kind='stable')[:TOP]
    return {(int(i),int(np.sign(coef[i]))) for i in order if abs(coef[i])>1e-10}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--check-only',action='store_true'); args=ap.parse_args()
    cases,audit=preflight()
    if args.check_only:
        print('PREFLIGHT COMPLETE: 48 original complementary cases; no models loaded.'); return
    import torch, joblib, gc
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    require(torch.cuda.is_available(),'CUDA required to reproduce original GPU precision')
    out=cfg.RESULTS_DIR/'revision_2'/'explainability'/datetime.datetime.now().strftime('local_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    protocol=dict(method='LIME-inspired local weighted ridge on native binary decision margins', model_seed=SEED, explanation_seeds=EXPLAIN_SEEDS, max_fit_random_masks=N_FIT, max_holdout_random_masks=N_TEST, small_mask_spaces='exhaustive enumeration up to 9 spans; 80/20 split if at least 3 spans', kernel_width=WIDTH, ridge_alpha=ALPHA, weight_normalization='mean one on fit masks', top_k=TOP, feature='position-specific whitespace-delimited spans', gpu_fp16=True, batch_size=cfg.EVAL_BATCH_SIZE, max_length=cfg.MAX_LENGTH, sample='all 48 complementary cases from original fixed stratified review sample; no replacement', caveat='Exploratory; no causal claims; coefficients are native margin units, not comparable across models; short texts may have no holdout; deletion can shift content into the Transformer truncation window.', versions=dict(torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__))
    protocol['versions'].update({p:md.version(p) for p in ('scikit-learn','transformers','joblib')})
    protocol['input_hashes']={'config.py':digest(Path(cfg.__file__)), 'explain_complementary_errors.py':digest(Path(__file__)), 'prepare_datasets.py':digest(Path(__file__).with_name('prepare_datasets.py')), 'review_sample':digest(cfg.RESULTS_DIR/'analysis_errors_prevalence'/'error_review_sample.csv')}
    pd.DataFrame(audit).to_csv(out/'source_audit.csv',index=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    checks=[]; fits=[]; weights=[]; stability=[]; reviews=[]; top_features=[]
    (out/'neighborhoods').mkdir()
    for d in cfg.DATASETS:
        classical={m:joblib.load(run_dir(d,m)/'model.joblib') for m in MODELS[:2]}
        for obj in classical.values(): require(list(obj['classifier'].classes_)==[0,1],'Unexpected classifier class order')
        path=run_dir(d,'xlm_roberta')/'model'
        tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True)
        net=AutoModelForSequenceClassification.from_pretrained(str(path),local_files_only=True).cuda().eval()
        require(net.config.num_labels==2,'Unexpected Transformer output')
        def margins(texts):
            result={}
            clean=[clean_classical(t) for t in texts]
            for m,obj in classical.items(): result[m]=np.asarray(obj['classifier'].decision_function(obj['vectorizer'].transform(clean)),dtype=float)
            vals=[]
            with torch.inference_mode():
                for i in range(0,len(texts),cfg.EVAL_BATCH_SIZE):
                    enc=tok([clean_transformer(t) for t in texts[i:i+cfg.EVAL_BATCH_SIZE]],padding=True,truncation=True,max_length=cfg.MAX_LENGTH,return_tensors='pt')
                    with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=True):
                        logits=net(**{k:v.cuda() for k,v in enc.items()}).logits
                    a=logits.float().cpu().numpy(); vals.extend(a[:,1]-a[:,0])
            result[MODELS[2]]=np.asarray(vals,dtype=float)
            require(all(np.isfinite(v).all() for v in result.values()),'Non-finite model margin')
            return result
        for case_index,case in enumerate([c for c in cases if c['dataset']==d]):
            key={k:case[k] for k in ('dataset','seed','sample_id','source','y_true','pattern')}
            raw=case['text']; spans=segments(raw); n=len(spans); require(n>0,'Empty spans')
            original=margins([raw]); matches={m:int(original[m][0]>0)==case[m] for m in MODELS}
            truncated=len(tok(clean_transformer(raw),truncation=False,verbose=False)['input_ids'])>cfg.MAX_LENGTH
            replayed_scores={m:float(original[m][0]) if m!=MODELS[2] else float(1/(1+np.exp(-np.clip(original[m][0],-700,700)))) for m in MODELS}
            score_matches={m:bool(np.isclose(replayed_scores[m],case['saved_scores'][m],rtol=1e-6,atol=1e-8)) for m in MODELS[:2]}
            for m in MODELS:
                checks.append(dict(key,model=m,original_prediction=case[m],replayed_prediction=int(original[m][0]>0),original_margin=float(original[m][0]),match=matches[m],batch_match=None,saved_score=case['saved_scores'][m],replayed_score=replayed_scores[m],score_difference=replayed_scores[m]-case['saved_scores'][m],classical_score_match=score_matches.get(m),span_count=n,truncated=truncated))
            reviews.append(dict(key,**{m:case[m] for m in MODELS},text=raw,all_predictions_match=all(matches.values()),classical_scores_match=all(score_matches.values()),included=False,truncated=truncated,author_interpretation='',annotation_notes=''))
            if not all(matches.values()) or not all(score_matches.values()):
                print('FLAG replay prediction/score mismatch:',d,case['sample_id'],flush=True); continue


            neighborhoods = [masks(n,es) for es in EXPLAIN_SEEDS]
            union=[]; lookup={}; selections=[]
            for x,n_fit in neighborhoods:
                ids=[]
                for row in x:
                    k=row.tobytes()
                    if k not in lookup:
                        lookup[k]=len(union); union.append(row)
                    ids.append(lookup[k])
                selections.append(np.asarray(ids,dtype=int))
            union=np.stack(union)
            texts=[perturb(raw,spans,a) for a in union]
            require(texts[0]==raw,'Original text reconstruction failed')
            ys=margins(texts)
            batch_matches=all(int(ys[m][0]>0)==case[m] for m in MODELS)
            for check in checks[-3:]:
                check['batch_match']=int(ys[check['model']][0]>0)==case[check['model']]
            reviews[-1]['all_predictions_match']=bool(batch_matches)
            if not batch_matches:
                print('FLAG batch replay mismatch:',d,case['sample_id'],flush=True)
                continue
            reviews[-1]['included']=True
            artifact=out/'neighborhoods'/('%s_%02d.npz'%(d,case_index))
            np.savez_compressed(artifact, masks=union,
                **{m:ys[m] for m in MODELS},
                **{'indices_%s'%es:ids for es,ids in zip(EXPLAIN_SEEDS,selections)},
                fit_counts=np.asarray([nf for _,nf in neighborhoods]),
                sample_id=np.asarray(case['sample_id']))
            tops={m:[] for m in MODELS}; coefficients={m:[] for m in MODELS}
            for es,(x,n_fit),ids in zip(EXPLAIN_SEEDS,neighborhoods,selections):
                for m,y in ys.items():
                    coef,diag=local_fit(x,y[ids],n_fit); tops[m].append(top_signed(coef)); coefficients[m].append(coef)
                    fits.append(dict(key,model=m,explanation_seed=es,**diag,batch_original_margin=float(y[0]),batch_prediction_match=True,neighborhood_file=str(artifact.relative_to(out))))
                    for i,c in enumerate(coef): weights.append(dict(key,model=m,explanation_seed=es,position=i,span=spans[i].group(),coefficient=float(c)))
            for m,sets in tops.items():
                js=[len(a&b)/len(a|b) if a|b else None for a,b in itertools.combinations(sets,2)]
                valid=[v for v in js if v is not None]
                stability.append(dict(key,model=m,signed_top5_jaccard_mean=float(np.mean(valid)) if valid else None))
                med=np.median(np.stack(coefficients[m]),axis=0)
                for rank,i in enumerate(np.argsort(-np.abs(med),kind='stable')[:TOP],1):
                    top_features.append(dict(key,model=m,rank=rank,position=int(i),span=spans[i].group(),median_coefficient=float(med[i]),sign_agreement_count=int(np.sum(np.sign(np.stack(coefficients[m])[:,i])==np.sign(med[i])))))
            print('DONE:',d,case['sample_id'],flush=True)
        del classical,net,tok; gc.collect(); torch.cuda.empty_cache()

        for name,rows in [('checks',checks),('fits',fits),('weights',weights),('stability',stability),('author_review',reviews),('top_features',top_features)]:
            frame=pd.DataFrame([r for r in rows if r['dataset']==d])

            for col in ('text','span'):
                if col in frame: frame[col]=frame[col].map(lambda v: "'"+v if v.lstrip().startswith(('=','+','-','@')) or v.startswith(('\t','\r','\n')) else v)
            frame.to_csv(out/(name+'_'+d+'.csv'),index=False,encoding='utf-8-sig')
    require(len(reviews)==len(cases) and len(checks)==len(cases)*3, 'Incomplete replay audit')
    included=sum(r['included'] for r in reviews)
    require(len(fits)==included*len(MODELS)*len(EXPLAIN_SEEDS), 'Incomplete explanation fits')
    if fits:
        f=pd.DataFrame(fits); st=pd.DataFrame(stability)
        summary=f.groupby(['dataset','model']).agg(fits=('explanation_seed','size'),median_train_r2=('train_r2','median'),median_unseen_r2=('unseen_r2','median'),unseen_r2_available=('unseen_r2','count')).reset_index()
        stab=st.groupby(['dataset','model']).signed_top5_jaccard_mean.median().rename('median_signed_top5_jaccard').reset_index()
        summary.merge(stab,on=['dataset','model']).to_csv(out/'diagnostic_summary.csv',index=False)
    (out/'complete.json').write_text(json.dumps(dict(cases=len(cases),replayed_cases=sum(r['all_predictions_match'] for r in reviews),included_cases=included,excluded_cases=len(cases)-included,fits=len(fits),expected_fits=48*3*3),indent=2),encoding='utf-8')
    print('EXPLAINABILITY COMPLETE:',out)

if __name__=='__main__': main()
