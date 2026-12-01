"""Target label budgets and feedback."""
import runtime as R
import ranking as A
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from types import SimpleNamespace
import json, random, time
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from tdfe.models import make_gbdt, probability
from tdfe.replay import Campaign, snapshot

QS=(1,2,5,10,20,40,80)
MODELS=('WITHIN','SRC+w1','SRC+w5','MATCHED')
METRICS=('NormalizedRecall10','AUROC','AUPRC')
OUT=R.ROOT/'results/label_budget_runs'

def index_hash(indices):
    return __import__('hashlib').sha256(np.asarray(indices,dtype=np.int64).tobytes()).hexdigest()

def nested_labels(pool, group_n, seed):
    shuffled=np.random.RandomState(seed).permutation(np.sort(pool))
    return {q:np.sort(shuffled[:len(pool) if q==80 else int(np.floor(q*group_n/100))]) for q in QS},shuffled

def matched(source,y,labels,seed):
    need=[int(np.sum(y[labels]==cls)) for cls in (0,1)]
    available=[source[y[source]==cls] for cls in (0,1)]
    if any(len(a)<n for a,n in zip(available,need)):return None
    rng=np.random.RandomState(seed)
    return np.sort(np.concatenate([rng.permutation(a)[:n] for a,n in zip(available,need)]))

def fit(c,indices,seed,weights=None):
    y=c.y[indices]
    assert len(y)>0
    if len(np.unique(y))==1:return None,float(y[0])
    model=make_gbdt(c.name,seed)
    model.fit(c.X[indices],y,sample_weight=weights)
    return model,None

def predict(fitted,X):
    model,constant=fitted
    return np.full(len(X),constant) if model is None else probability(model,X)

def evaluation(y,scores,seed,constant=False):
    order=np.random.RandomState(seed).permutation(len(y)) if constant else np.argsort(-scores,kind='stable')
    assert np.array_equal(np.sort(order),np.arange(len(y)))
    k=int(np.floor(.1*len(y))); F=int(y.sum()); detected=int(y[order[:k]].sum())
    normalized=R.count_metrics(SimpleNamespace(y_T=y),order)['NormalizedRecall@10']
    values=dict(NormalizedRecall10=normalized,
                AUROC=float(roc_auc_score(y,scores)) if 0<F<len(y) else None,
                AUPRC=float(average_precision_score(y,scores)) if F else None,
                n_T=len(y),F_T=F,k_T=k,detected10=detected)
    return values,order

def signed_rank_exhaustive(diff):
    d=np.asarray(diff,dtype=float);d=d[d!=0]
    if not len(d):return 0.,1.,1
    ranks=rankdata(np.abs(d),method='average'); total=ranks.sum()
    wplus=ranks[d>0].sum();observed=min(wplus,total-wplus)
    n=len(d); signs=((np.arange(2**n)[:,None]>>np.arange(n))&1)
    sums=signs@ranks
    p=float(np.mean(np.minimum(sums,total-sums)<=observed+1e-12))
    return float(observed),p,2**n

def collect_online(c,source,pool,budget,seed,initial_scores):
    campaign=Campaign(c.X[pool],None,c.X[source],c.y[source],None,np.zeros(len(source)),c.y[pool],None)
    scheduler=A.FeedbackScheduler(c.name,seed,weight=5,initial_scores=initial_scores)
    done=[]; rounds=[];rng=random.Random(seed)
    while len(done)<budget:
        state=snapshot(campaign,done,50,len(rounds))
        selected=scheduler.select(state,rng)
        batch=selected[:budget-len(done)]
        assert batch and not set(batch)&set(done) and len(set(batch))==len(batch)
        assert all(0<=i<len(pool) for i in batch)
        done.extend(batch)
        rounds.append(dict(round=len(rounds),collected_before=len(done)-len(batch),selected=selected,revealed=batch))
    assert len(done)==budget
    return pool[np.asarray(done,dtype=int)],rounds

def split(c,fold,seed):
    if c.name=='TR':
        p=R.ROOT/'results/deployment_runs'/f'WITHIN__{fold.group}__s{seed}.npz'
        z=np.load(p);pool=z['source_indices'];target=z['target_indices']
        expected_pool,expected_test=train_test_split(fold.target,test_size=.2,stratify=c.y[fold.target],random_state=seed)
        assert np.array_equal(pool,np.sort(expected_pool)) and np.array_equal(target,np.sort(expected_test))
        reference=dict(path=p.relative_to(R.ROOT).as_posix(),sha256=R.digest(p),training_seed=seed)
    else:
        pool,target=train_test_split(fold.target,test_size=.2,stratify=c.y[fold.target],random_state=seed)
        pool,target=np.sort(pool),np.sort(target);reference=None
    assert np.array_equal(np.sort(np.r_[pool,target]),np.sort(fold.target))
    assert not np.intersect1d(pool,target).size and not np.intersect1d(fold.source,fold.target).size
    return pool,target,reference

def worker(task):
    fold_id,seed=task
    with threadpool_limits(limits=1):
        c=A.CORPORA[A.FOLDS[fold_id].corpus];fold=A.FOLDS[fold_id]
        OUT.mkdir(parents=True,exist_ok=True);path=OUT/f'{fold_id}__s{seed}.json'
        if path.exists():return json.loads(path.read_text(encoding='utf-8'))
        start=time.perf_counter();source=fold.source;pool,target,reference=split(c,fold,seed)
        labels,shuffle=nested_labels(pool,len(fold.target),seed)
        base=dict(stage='Target label budgets',fold=fold_id,corpus=c.name,group=fold.group,
                  seed=seed,training_seed=seed,split_seed=seed,
                  feature_sha256=A.source_hashes()[c.name],model_params=make_gbdt(c.name,seed).get_params(),
                  source_hash=index_hash(source),pool_hash=index_hash(pool),target_hash=index_hash(target),
                  within_reference=reference,implementation_sha256=R.digest(__file__),batch_size=50,
                  stable_nonconstant_ties=True,constant_tie_seed=seed)
        commit=R.provenance();rows=[];arrays=dict(source_indices=source,pool_indices=pool,target_indices=target,
                       pool_permutation=shuffle,seed=seed,git_commit=commit,base_config_json=json.dumps(base,sort_keys=True))
        def save(model,q,indices,weights,fitted=None,na_reason='',collected=None):
            constant=False
            key=f'{model.replace("+","_")}_{q}'
            requested=indices
            if indices is not None:
                counts=np.bincount(c.y[indices].astype(int),minlength=2)
                if np.all(counts>0) and counts.min()==1 and make_gbdt(c.name,seed).early_stopping is True:
                    arrays[key+'_requested_train']=indices
                    indices=None
                    na_reason='one member in minority class; B1 stratified early-stopping validation requires at least two'
            config=dict(base,model=model,q=q,training_indices_hash=None if indices is None else index_hash(indices),
                        weight=None if weights is None else __import__('hashlib').sha256(weights.tobytes()).hexdigest(),
                        requested_training_indices_hash=None if requested is None else index_hash(requested),
                        single_class_rule='constant probability; seeded random tie order',na_reason=na_reason)
            if indices is None:values={m:None for m in METRICS};values.update(n_T=len(target),F_T=int(c.y[target].sum()),k_T=int(.1*len(target)),detected10=None)
            else:
                fitted=fit(c,indices,seed,weights) if fitted is None else fitted
                constant=fitted[0] is None
                scores=predict(fitted,c.X[target]);values,order=evaluation(c.y[target],scores,seed,constant)
                arrays[key+'_scores']=scores;arrays[key+'_order']=order;arrays[key+'_train']=indices
                if weights is not None:arrays[key+'_weights']=weights
            row=dict(fold=fold_id,corpus=c.name,axis=fold.axis,group=fold.group,seed=seed,model=model,q=q,
                     n_g=len(fold.target),n_S=len(source),F_S=int(c.y[source].sum()),n_P=len(pool),F_P=int(c.y[pool].sum()),
                     n_L=0 if q==0 else len(labels[q]),F_L=0 if q==0 else int(c.y[labels[q]].sum()),
                     n_train=None if indices is None else len(indices),F_train=None if indices is None else int(c.y[indices].sum()),
                     n_requested_train=None if requested is None else len(requested),F_requested_train=None if requested is None else int(c.y[requested].sum()),
                     labels_collected=None if collected is None else len(collected),
                     failures_collected=None if collected is None else int(c.y[collected].sum()),
                     constant_score=constant,NA_reason=na_reason,**values,config_hash=R.sha_config(config),git_commit=commit,
                     config=config,order_path=path.with_suffix('.npz').relative_to(R.ROOT).as_posix())
            rows.append(row)
        src=fit(c,source,seed);save('SRC',0,source,None,src)
        for q in QS:
            L=labels[q];arrays[f'L_{q}']=L
            save('WITHIN',q,L,None)
            for name,w in [('SRC+w1',1.),('SRC+w5',5.)]:
                train=np.r_[source,L];weights=np.r_[np.ones(len(source)),np.full(len(L),w)]
                save(name,q,train,weights)
            m=matched(source,c.y,L,seed)
            save('MATCHED',q,m,None,na_reason='source cannot supply requested class counts' if m is None else '')
        budget=int(np.floor(.1*len(fold.target)))
        observed,rounds=collect_online(c,source,pool,budget,seed,predict(src,c.X[pool]))
        arrays['online_observed_indices']=observed
        save('ONLINE-final',0,np.r_[source,observed],np.r_[np.ones(len(source)),np.full(len(observed),5.)],collected=observed)
        arrays['online_rounds_json']=json.dumps(rounds)
        np.savez_compressed(path.with_suffix('.npz'),**arrays)
        payload=dict(rows=rows,online_rounds=rounds,base_config=base,wall_seconds=time.perf_counter()-start,
                     npz_sha256=R.digest(path.with_suffix('.npz')))
        path.write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8')
        return payload

def folds():
    return [f for f in A.FOLDS.values() if (f.corpus,f.axis) in [('TR','generator'),('DS','road'),('SD','generator')]]

def validate(selected):
    rows=[];comparisons=[];hashes=A.source_hashes();replay_commit=R.provenance()
    for f in selected:
        c=A.CORPORA[f.corpus]
        for seed in range(10):
            p=OUT/f'{f.id}__s{seed}.json';payload=json.loads(p.read_text(encoding='utf-8'));z=np.load(p.with_suffix('.npz'))
            assert R.digest(p.with_suffix('.npz'))==payload['npz_sha256']
            source=f.source;pool,target,reference=split(c,f,seed)
            for key,a in [('source_indices',source),('pool_indices',pool),('target_indices',target)]:assert np.array_equal(z[key],a)
            labels,shuffle=nested_labels(pool,len(f.target),seed);assert np.array_equal(z['pool_permutation'],shuffle)
            assert len(payload['rows'])==30
            assert set((r['model'],r['q']) for r in payload['rows'])=={('SRC',0),('ONLINE-final',0)}|{(m,q) for m in MODELS for q in QS}
            for q in QS:assert np.array_equal(z[f'L_{q}'],labels[q])
            for row in payload['rows']:
                assert row['config_hash']==R.sha_config(row['config']) and row['git_commit']==str(z['git_commit'])
                assert row['seed']==seed==row['config']['training_seed']
                assert row['config']['model_params']==make_gbdt(c.name,seed).get_params()
                assert row['config']['feature_sha256']==hashes[c.name]
                if row['q']:
                    assert row['n_L']==len(labels[row['q']]) and row['F_L']==int(c.y[labels[row['q']]].sum())
                if not row['NA_reason']:
                    key=f'{row["model"].replace("+","_")}_{row["q"]}';train=z[key+'_train']
                    assert index_hash(train)==row['config']['training_indices_hash'] and not np.intersect1d(train,target).size
                    assert len(train)==row['n_train'] and int(c.y[train].sum())==row['F_train']
                    assert row['constant_score']==(len(np.unique(c.y[train]))==1)
                    if row['model']=='SRC':assert np.array_equal(train,source)
                    elif row['model']=='WITHIN':assert np.array_equal(train,labels[row['q']])
                    elif row['model']=='MATCHED':assert np.array_equal(train,matched(source,c.y,labels[row['q']],seed))
                    else:
                        local=z['online_observed_indices'] if row['model']=='ONLINE-final' else labels[row['q']]
                        assert np.array_equal(train,np.r_[source,local])
                        weight=1. if row['model']=='SRC+w1' else 5.
                        assert np.array_equal(z[key+'_weights'],np.r_[np.ones(len(source)),np.full(len(local),weight)])
                    values,order=evaluation(c.y[target],z[key+'_scores'],seed,row['constant_score'])
                    assert np.array_equal(order,z[key+'_order'])
                    for k,v in values.items():assert (v is None and row[k] is None) or v is not None and abs(v-row[k])<1e-12

                    row['NormalizedRecall10']=values['NormalizedRecall10']
                    row['metric_replay_commit']=replay_commit
                    row['metric_replay_config_hash']=R.sha_config(dict(fitted_config_hash=row['config_hash'],
                        saved_scores_sha256=payload['npz_sha256'],evaluator_sha256=R.digest(R.ROOT/'tdfe/replay.py'),
                        metric='original count_metrics NormalizedRecall@10'))
                    if row['model']=='MATCHED':assert len(train)==len(labels[row['q']]) and c.y[train].sum()==c.y[labels[row['q']]].sum()
                if row['model']=='ONLINE-final':
                    obs=z['online_observed_indices'];assert len(obs)==row['labels_collected']==int(np.floor(.1*len(f.target)))
                    assert len(np.unique(obs))==len(obs) and np.isin(obs,pool).all()
                    round_log=json.loads(str(z['online_rounds_json']));assert round_log==payload['online_rounds']
                    observed_local=[i for round_row in round_log for i in round_row['revealed']]
                    assert np.array_equal(obs,pool[observed_local]) and row['failures_collected']==int(c.y[obs].sum())
                if row['NA_reason']:
                    if 'one member' in row['NA_reason']:
                        key=f'{row["model"].replace("+","_")}_{row["q"]}'
                        requested=z[key+'_requested_train']
                        assert np.bincount(c.y[requested].astype(int),minlength=2).min()==1
                        assert index_hash(requested)==row['config']['requested_training_indices_hash']
                        assert row['n_requested_train']==len(requested) and row['F_requested_train']==int(c.y[requested].sum())
                    else:assert row['model']=='MATCHED' and matched(source,c.y,labels[row['q']],seed) is None
                rows.append({k:v for k,v in row.items() if k!='config'})
            if c.name=='TR':
                within=np.load(R.ROOT/reference['path']);w=next(r for r in payload['rows'] if r['model']=='WITHIN' and r['q']==80)
                expected=R.count_metrics(SimpleNamespace(y_T=c.y[target]),within['order'])['NormalizedRecall@10']
                score_diff=float(np.max(np.abs(z['WITHIN_80_scores']-within['scores'])))
                comparisons.append(dict(fold=f.id,seed=seed,reference_recall=expected,target_recall=w['NormalizedRecall10'],difference=w['NormalizedRecall10']-expected,
                                        score_max_abs_diff=score_diff,training_seed_difference=0))
                assert w['NormalizedRecall10']==expected and score_diff==0.,comparisons[-1]
    return pd.DataFrame(rows),comparisons

def report(frame,comparisons,complete):
    columns=['fold', 'corpus', 'axis', 'group', 'seed', 'model', 'q', 'n_g', 'n_S', 'F_S', 'n_P', 'F_P', 'n_L', 'F_L', 'n_train', 'F_train', 'n_requested_train', 'F_requested_train', 'labels_collected', 'failures_collected', 'constant_score', 'NA_reason', 'NormalizedRecall10', 'AUROC', 'AUPRC', 'n_T', 'F_T', 'k_T', 'detected10']
    frame.reindex(columns=columns).to_csv(R.final_path('rq3_labels','label_budget_runs.csv'),index=False, lineterminator='\n')
    curves=[]
    for f,sub in frame.groupby('fold',sort=False):
        for q in QS:
            for model in (*MODELS,'SRC','ONLINE-final'):
                block=sub[(sub.model==model)&(sub.q==(0 if model in ['SRC','ONLINE-final'] else q))].sort_values('seed')
                row=dict(fold=f,corpus=block.iloc[0].corpus,group=block.iloc[0].group,q=q,model=model,
                         replicates=len(block),valid_replicates=int(block.NormalizedRecall10.notna().sum()),
                         reference=model in ['SRC','ONLINE-final'],NA_replicates=int(block.NA_reason.fillna('').ne('').sum()))
                replay_hashes=block.metric_replay_config_hash.fillna('NA').tolist()
                provenance=dict(fold=f,q=q,model=model,training_seeds=block.seed.tolist(),
                                fitted_config_hashes=block.config_hash.tolist(),metric_replay_config_hashes=replay_hashes,
                                aggregation='mean and numpy/pandas linear empirical quantile .025/.975; exclude NA')
                row.update(training_seeds=json.dumps(block.seed.tolist()),fitted_config_hashes=json.dumps(block.config_hash.tolist()),
                           fitted_commits=json.dumps(block.git_commit.tolist()),metric_replay_config_hashes=json.dumps(replay_hashes),
                           aggregate_config_hash=R.sha_config(provenance),aggregation_commit=R.provenance())
                for metric in (*METRICS,'n_L','F_L','F_T','labels_collected','failures_collected'):
                    vals=block[metric].dropna();row[metric+'_mean']=None if vals.empty else float(vals.mean())
                    row[metric+'_p025']=None if vals.empty else float(vals.quantile(.025));row[metric+'_p975']=None if vals.empty else float(vals.quantile(.975))
                curves.append(row)
    curve=pd.DataFrame(curves);curve.drop(columns=['fitted_config_hashes','fitted_commits','metric_replay_config_hashes','aggregate_config_hash','aggregation_commit']).to_csv(R.final_path('rq3_labels','target_learning_curve.csv'),index=False, lineterminator='\n')
    summaries=[];contrasts=[]
    for f,sub in frame.groupby('fold',sort=False):
        pivot=sub.pivot(index='seed',columns=['model','q'],values='NormalizedRecall10')
        mean=pivot.mean();src=float(mean['SRC',0]);within=float(mean['WITHIN',80]);den=within-src
        candidates=[(m,float(mean[m,10])) for m in MODELS if m != 'MATCHED'];best=max(candidates,key=lambda v:v[1])
        differences=(pivot['SRC+w5',10]-pivot['ONLINE-final',0]).to_numpy();stat,p,nperm=signed_rank_exhaustive(differences)
        summaries.append(dict(fold=f,corpus=sub.iloc[0].corpus,group=sub.iloc[0].group,SRC=src,WITHIN80=within,
                              denominator=den,BEST10=best[1],BEST10_model=best[0],delta=float(np.mean(differences)),
                              delta_p025=float(np.quantile(differences,.025)),delta_p975=float(np.quantile(differences,.975)),
                              wilcoxon_statistic=stat,p_unadjusted=p,sign_permutations=nperm,permutation_seed=0,
                              nonpositive_denominator=den<=0))
        for q in QS:
            d=(pivot['WITHIN',q]-pivot['MATCHED',q]).dropna()
            contrasts.append(dict(fold=f,q=q,valid_pairs=len(d),WITHIN_minus_MATCHED_mean=None if d.empty else float(d.mean()),
                                  p025=None if d.empty else float(d.quantile(.025)),p975=None if d.empty else float(d.quantile(.975))))
    summary=pd.DataFrame(summaries);summary.to_csv(R.final_path('rq3_labels','label_budget_summary.csv'),index=False, lineterminator='\n')
    pd.DataFrame(contrasts).to_csv(R.final_path('rq3_labels','label_budget_matched.csv'),index=False, lineterminator='\n')
    pd.DataFrame(comparisons).to_csv(R.ROOT/'results/label_within_validation.csv',index=False, lineterminator='\n')
    audit=dict(status='PASS',complete=complete,folds=summary.shape[0],replicates=len(frame)//30,model_evaluations=len(frame),
               source_hashes=A.source_hashes(),git_commit=R.provenance(),within_exact_all_replicates=True,
               online_exact_label_budget_all_runs=True,NA_model_evaluations=int(frame.NA_reason.fillna('').ne('').sum()),
               constant_score_evaluations=int(frame.constant_score.sum()))
    (R.ROOT/'results/label_budget_checks.json').write_text(json.dumps(audit,indent=2),encoding='utf-8', newline='\n')
    return audit

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['all', 'report'])
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    A.initialize()
    selected = folds()
    if args.stage == 'all':
        tasks = [(fold.id, seed) for fold in selected for seed in range(10)]
        with ProcessPoolExecutor(max_workers=args.workers, initializer=A.initialize) as pool:
            pending = [pool.submit(worker, task) for task in tasks]
            for future in as_completed(pending):
                future.result()
    frame, comparisons = validate(selected)
    report(frame, comparisons, True)

if __name__ == '__main__':
    main()
