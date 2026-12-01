"""Information-boundary checks and source learning curves."""
import runtime as R
import ranking as A
import labels as LB
import label_uncertainty
import protocol as C
import argparse,json,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from tdfe.models import make_gbdt

def source_worker(task):
    fold_id,seed,gate=task
    with threadpool_limits(limits=1):
        f=A.FOLDS[fold_id];c=A.CORPORA[f.corpus];label_run=LB.OUT/f'{fold_id}__s{seed}.npz'
        with np.load(label_run) as z:
            target=z['target_indices'];source=z['source_indices'];reference=z['SRC_0_scores']
        assert np.array_equal(source,f.source)
        config,ch,commit=C.identity('full_source_validation' if gate else 'source_learning_curve',fold=fold_id,seed=seed,
            label_budget_sha256=R.digest(label_run),feature_sha256=A.source_hashes()[c.name],model_params=make_gbdt(c.name,seed).get_params())
        path=R.ROOT/('results/source_learning_runs/gates' if gate else 'results/source_learning_runs/curves')/f'{fold_id}__s{seed}.json'
        cached=C.cached(path,ch)
        if cached:return cached
        start=time.perf_counter();arrays=dict(source_indices=source,target_indices=target);rows=[]
        shuffle=np.random.RandomState(seed).permutation(np.sort(source));arrays['source_permutation']=shuffle
        for pct in ([100] if gate else [1,2,5,10,20,40,80]):
            indices=source if pct==100 else np.sort(shuffle[:int(np.floor(pct*len(source)/100))])
            counts=np.bincount(c.y[indices].astype(int),minlength=2);reason='';constant=False
            if np.all(counts>0) and counts.min()==1 and make_gbdt(c.name,seed).early_stopping is True:
                reason='one minority row: original stratified early stopping cannot fit'
                scores=None;values={m:None for m in LB.METRICS};values.update(n_T=len(target),F_T=int(c.y[target].sum()))
            else:
                fitted=LB.fit(c,indices,seed);constant=fitted[0] is None
                scores=LB.predict(fitted,c.X[target]);values,order=LB.evaluation(c.y[target],scores,seed,constant)
                arrays[f'SRC_{pct}_scores']=scores;arrays[f'SRC_{pct}_order']=order
            arrays[f'SRC_{pct}_train']=indices
            if gate:
                exact=scores is not None and np.array_equal(scores,reference)
                if not exact:C.stop('Full-source score vectors differ',fold=fold_id,seed=seed,
                                    max_abs_diff=None if scores is None else float(np.max(np.abs(scores-reference))))
            row=dict(fold=fold_id,corpus=f.corpus,axis=f.axis,group=f.group,seed=seed,source_percent=pct,
                     n_source_full=len(source),n_train=len(indices),F_train=int(counts[1]),constant_score=constant,
                     NA_reason=reason,**values,config_hash=ch,git_commit=commit)
            rows.append(row)
        path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path.with_suffix('.npz'),**arrays)
        data=dict(config=config,config_hash=ch,git_commit=commit,rows=rows,score_exact=True if gate else None,
                  npz_sha256=R.digest(path.with_suffix('.npz')),wall_seconds=time.perf_counter()-start)
        C.save(path,data);return data


def dispatch(fn,tasks,workers):
    with ProcessPoolExecutor(max_workers=workers,initializer=C.initialize) as pool:
        pending={pool.submit(fn,t):t for t in tasks}
        for n,future in enumerate(as_completed(pending),1):
            try:result=future.result()
            except Exception as e:
                for p in pending:p.cancel()
                raise
            print(json.dumps(dict(completed=n,total=len(tasks),task=pending[future])),flush=True)

def exchange_at(x,y,target,n_target,n_source):
    valid=np.isfinite(y);x=np.asarray(x)[valid];y=np.asarray(y)[valid]
    if not np.isfinite(target):return None,'target_NA',None
    hit=np.flatnonzero(y>=target)
    if not len(hit):return n_source/n_target,'beyond_reach',float(n_source)
    j=int(hit[0])
    if j==0:return float(x[0]/n_target),'left_grid_limited',float(x[0])
    alpha=(target-y[j-1])/(y[j]-y[j-1])
    n=float(np.exp(np.log(x[j-1])+alpha*(np.log(x[j])-np.log(x[j-1]))))
    return n/n_target,'interpolated',n

def report_source():
    rows=[]
    for directory in ['gates','curves']:
        for path in (R.ROOT/'results/source_learning_runs'/directory).glob('*.json'):
            data=json.loads(path.read_text(encoding='utf-8'))
            assert R.digest(path.with_suffix('.npz'))==data['npz_sha256'];rows+=data['rows']
    frame=pd.DataFrame(rows);assert len(frame)==11*10*8
    frame.drop(columns=['config_hash','git_commit']).to_csv(R.final_path('rq3_labels','source_learning_curve.csv'),index=False, lineterminator='\n')
    out=[]
    for f in C.selected():
        group=frame[frame.fold==f.id]
        curve=group.groupby('source_percent').agg(n=('n_train','mean'),recall=('NormalizedRecall10','mean'),auc=('AUROC','mean'))
        gain40=100*(curve.loc[100,'recall']-curve.loc[40,'recall']);gain80=100*(curve.loc[100,'recall']-curve.loc[80,'recall'])
        for q in LB.QS:
            scores=[];counts=[];Fs=[]
            for seed in range(10):
                label_run=LB.OUT/f'{f.id}__s{seed}.json';data=json.loads(label_run.read_text(encoding='utf-8'))
                row=next(r for r in data['rows'] if r['model']=='WITHIN' and r['q']==q)
                z=np.load(label_run.with_suffix('.npz'))
                if not row['NA_reason']:
                    scores.append(LB.evaluation(A.CORPORA[f.corpus].y[z['target_indices']],z[f'WITHIN_{q}_scores'],seed,row['constant_score'])[0]['NormalizedRecall10'])
                counts.append(row['n_L']);Fs.append(row['F_T'])
            target=float(np.mean(scores)) if scores else np.nan;n_target=float(np.mean(counts))
            rate,flag,nstar=exchange_at(curve.n.values,curve.recall.values,target,n_target,len(f.source))
            out.append(dict(fold=f.id,corpus=f.corpus,group=f.group,q=q,n_target=n_target,n_source_star=nstar,
                exchange_rate=rate,status=flag,target_recall=target,target_valid_replicates=len(scores),
                F_T_min=min(Fs),F_T_max=max(Fs),source_gain_40_to_100_pp=gain40,source_gain_80_to_100_pp=gain80))
    exchange=pd.DataFrame(out);exchange.to_csv(R.final_path('rq3_labels','label_exchange.csv'),index=False, lineterminator='\n')
    labels=pd.read_csv(R.final_path('rq3_labels','label_budget_runs.csv'))
    label_uncertainty.report(frame, labels)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['gate','curves','boundary-gate','mutants','ga','source-report','boundary-report']);parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();C.initialize();R.provenance()
    if args.stage in ['gate','curves']:
        if args.stage=='curves':assert len(list((R.ROOT/'results/source_learning_runs/gates').glob('*.json')))==110
        dispatch(source_worker,[(f.id,s,args.stage=='gate') for f in C.selected() for s in range(10)],args.workers)
    elif args.stage.startswith('boundary') or args.stage in ['mutants','ga']:
        import boundary as B
        B.launch(args.stage,args.workers)
    elif args.stage == 'source-report':
        report_source()
    else:
        import boundary as boundary
        boundary.report()

if __name__ == '__main__':
    main()
