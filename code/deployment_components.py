"""TRAVEL deployment gap decomposition."""
import runtime as R
import ranking as A
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import time
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from tdfe.data import Fold
from tdfe.models import make_gbdt, probability

METRICS = ['AUROC', 'AUPRC', 'NormalizedRecall@5', 'NormalizedRecall@10', 'NormalizedRecall@20',
           'APFD', 'Recall@5', 'Recall@10', 'Recall@20']


def evaluate(c, fold, scores):
    y = c.y[fold.target]; order = np.argsort(-scores, kind='stable')
    values = R.count_metrics(SimpleNamespace(y_T=y), order)
    values.update(AUROC=float(roc_auc_score(y, scores)), AUPRC=float(average_precision_score(y, scores)))
    for budget in [5, 10, 20]:
        k = int(np.floor(budget/100*len(y)))
        values[f'detected{budget}'] = int(y[order[:k]].sum()); values[f'capacity{budget}'] = min(k, int(y.sum()))
    return values, order


def worker(task):
    protocol, group, seed = task
    with threadpool_limits(limits=1):
        c = A.CORPORA['TR']; identity = f'{protocol}__{group}__s{seed}'
        out = R.ROOT / 'results/deployment_runs'; out.mkdir(parents=True, exist_ok=True); path = out / (identity+'.json')
        if path.exists(): return json.loads(path.read_text(encoding='utf-8'))
        start = time.perf_counter()
        if protocol == 'POOLED': fold = A.FOLDS[f'TR-random-{seed}']
        elif protocol == 'HELD-OUT': fold = A.FOLDS[f'TR-generator-{group}']
        else:
            ids = np.flatnonzero(c.axes['generator'] == group)
            source, target = train_test_split(ids, test_size=.2, stratify=c.y[ids], random_state=seed)
            fold = Fold(identity, 'TR', 'within_generator', group, np.sort(target), np.sort(source))
            assert np.all(c.axes['generator'][fold.source] == group) and np.all(c.axes['generator'][fold.target] == group)
        if protocol == 'WITHIN':
            scores = probability(make_gbdt('TR', seed).fit(c.X[fold.source], c.y[fold.source]), c.X[fold.target])
        else: scores = A.raw_prior(c, fold, seed)
        values, order = evaluate(c, fold, scores); commit = R.provenance()
        row = dict(protocol=protocol, generator=group, seed=seed, fold=fold.id, **values,
                   n_source=len(fold.source), F_source=int(c.y[fold.source].sum()), git_commit=commit,
                   source_sha256=A.source_hashes()['TR'], wall_seconds=time.perf_counter()-start)
        orderpath = path.with_suffix('.npz')
        np.savez_compressed(orderpath, order=order, scores=scores, source_indices=fold.source,
                            target_indices=fold.target, seed=seed, git_commit=commit)
        row['order_path'] = orderpath.relative_to(R.ROOT).as_posix()
        path.write_text(json.dumps(row, indent=2, default=lambda v: v.item()), encoding='utf-8'); return row


def aggregate(sub, weight):
    result = {}
    for metric in METRICS:
        if weight == 'failure count' and metric.startswith('Recall@'):
            b = metric.split('@')[1]; result[metric] = sub['detected'+b].sum()/sub.F.sum()
        elif weight == 'failure count' and metric.startswith('NormalizedRecall@'):
            b = metric.split('@')[1]
            result[metric] = sub['detected'+b].sum()/sub['capacity'+b].sum()
        else:
            weights = sub.n if weight == 'test count' else sub.F
            result[metric] = float(np.average(sub[metric], weights=weights))
    return result


def report():
    A.initialize(); c = A.CORPORA['TR']; out = R.ROOT/'results'
    frame = pd.DataFrame([json.loads(p.read_text(encoding='utf-8')) for p in (out/'deployment_runs').glob('*.json')])
    groups = sorted(np.unique(c.axes['generator'])); assert len(groups) == 4 and len(frame) == 70
    assert not frame.duplicated(['protocol', 'generator', 'seed']).any()
    expected = {('POOLED', 'all', s) for s in range(10)} | {('WITHIN', g, s) for g in groups for s in range(10)} | {('HELD-OUT', g, s) for g in groups for s in range(5)}
    assert set(frame[['protocol','generator','seed']].itertuples(index=False,name=None)) == expected
    for row in frame.to_dict('records'):
        z = np.load(R.ROOT/row['order_path']); target = z['target_indices']; source = z['source_indices']
        assert not np.intersect1d(source,target).size
        f = Fold(row['fold'],'TR','validation',row['generator'],target,source)
        values, order = evaluate(c,f,z['scores']); assert np.array_equal(order,z['order'])
        for m in METRICS: assert abs(values[m]-row[m]) < 1e-12
        if row['protocol'] == 'WITHIN': assert set(c.axes['generator'][source]) == {row['generator']}
    frame.to_csv(out/'deployment_runs.csv',index=False, lineterminator='\n')
    pooled = frame[frame.protocol=='POOLED'][METRICS].mean(); within = frame[frame.protocol=='WITHIN']; held = frame[frame.protocol=='HELD-OUT']
    held_means = held.groupby('generator').mean(numeric_only=True).reset_index()
    accounting = []; aggregate_rows = []
    for weight in ['test count','failure count']:
        per_replicate = [aggregate(sub,weight) for _,sub in within.groupby('seed')]
        w = pd.DataFrame(per_replicate).mean(); h = aggregate(held_means,weight)
        for metric in METRICS:
            accounting.append(dict(metric=metric,aggregation=weight,POOLED=float(pooled[metric]),WITHIN=float(w[metric]),
                                   HELD_OUT=float(h[metric]),P_minus_W=float(pooled[metric]-w[metric]),W_minus_H=float(w[metric]-h[metric])))
            assert abs((pooled[metric]-h[metric]) - ((pooled[metric]-w[metric])+(w[metric]-h[metric]))) < 1e-12
        for seed,values in enumerate(per_replicate): aggregate_rows.append(dict(protocol='WITHIN',aggregation=weight,split_seed=seed,**values))
    # Failure-weighted mean of fold-normalized recalls.
    for budget in [5,10,20]:
        metric=f'NormalizedRecall@{budget}'
        w=float(np.mean([np.average(s[metric],weights=s.F) for _,s in within.groupby('seed')]))
        h=float(np.average(held_means[metric],weights=held_means.F))
        accounting.append(dict(metric=metric,aggregation='failure-count-weighted fold-normalized mean',
                               POOLED=float(pooled[metric]),WITHIN=w,HELD_OUT=h,
                               P_minus_W=float(pooled[metric]-w),W_minus_H=w-h))
    accounting = pd.DataFrame(accounting); accounting.to_csv(R.final_path('rq3_labels','deployment_components.csv'),index=False, lineterminator='\n')
    pd.DataFrame(aggregate_rows).to_csv(out/'deployment_replicates.csv',index=False, lineterminator='\n')
    sd = c.X.std(axis=0); keep = sd>0; Z = (c.X[:,keep]-c.X[:,keep].mean(axis=0))/sd[keep]
    details = []; novelty_rows = []
    for group in groups:
        f = A.FOLDS[f'TR-generator-{group}']; distance = cKDTree(Z[f.source]).query(Z[f.target],k=1)[0]
        w = within[within.generator==group]; h = held[held.generator==group]
        details.append(dict(generator=group,n=len(f.target),F=int(c.y[f.target].sum()),within_test_n_mean=float(w.n.mean()),
                            within_test_F_mean=float(w.F.mean()),within_AUROC=float(w.AUROC.mean()),heldout_AUROC=float(h.AUROC.mean()),
                            within_NormalizedRecall10=float(w['NormalizedRecall@10'].mean()),heldout_NormalizedRecall10=float(h['NormalizedRecall@10'].mean()),
                            within_raw_Recall10=float(w['Recall@10'].mean()),heldout_raw_Recall10=float(h['Recall@10'].mean()),
                            nearest_neighbour_novelty=float(np.median(distance))))
        for row in w.to_dict('records'):
            z = np.load(R.ROOT/row['order_path']); d = cKDTree(Z[z['source_indices']]).query(Z[z['target_indices']],k=1)[0]
            novelty_rows.append(dict(protocol='WITHIN',generator=group,seed=row['seed'],novelty=float(np.median(d))))
    for row in frame[frame.protocol=='POOLED'].to_dict('records'):
        z = np.load(R.ROOT/row['order_path']); d = cKDTree(Z[z['source_indices']]).query(Z[z['target_indices']],k=1)[0]
        novelty_rows.append(dict(protocol='POOLED',generator='all',seed=row['seed'],novelty=float(np.median(d))))
    pd.DataFrame(details).to_csv(R.final_path('rq3_labels','deployment_generators.csv'),index=False, lineterminator='\n'); pd.DataFrame(novelty_rows).to_csv(out/'deployment_distances.csv',index=False, lineterminator='\n')
    audit = dict(status='PASS',runs=70,pooled_replicates=10,within_replicates_per_generator=10,heldout_training_seeds=5,
                 within_training='same generator only',source_sha256=A.source_hashes()['TR'],git_commit=R.provenance(),
                 failure_weighted_raw_recall='sum detected / sum failures',
                 failure_weighted_normalized_recall='sum detected / sum min(floor(B*n),F); pooled ceiling normalization',
                 aggregation='WITHIN weighted within each split replicate then mean over 10; HELD-OUT seed mean per generator then weighted')
    (out/'deployment_checks.json').write_text(json.dumps(audit,indent=2),encoding='utf-8', newline='\n')
    print(json.dumps(audit),flush=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['run','report']); p.add_argument('--workers',type=int,default=4); args=p.parse_args(); R.provenance()
    if args.stage=='run':
        A.initialize(); groups=sorted(np.unique(A.CORPORA['TR'].axes['generator']))
        tasks=[('POOLED','all',s) for s in range(10)]+[('WITHIN',g,s) for g in groups for s in range(10)]+[('HELD-OUT',g,s) for g in groups for s in range(5)]
        start=time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers,initializer=A.initialize) as pool:
            futures={pool.submit(worker,t):t for t in tasks}
            for n,future in enumerate(as_completed(futures),1):
                future.result(); print(json.dumps(dict(completed=n,total=70,elapsed_s=round(time.perf_counter()-start,1),last=futures[future])),flush=True)
    report()


if __name__=='__main__': main()
