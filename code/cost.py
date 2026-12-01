"""Cost intervention with NSGA-II."""
import runtime as R
import ranking_analysis as PA
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from datetime import datetime
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler
from threadpoolctl import threadpool_limits

import pymoo
from pymoo.core.crossover import Crossover
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.factory import get_sampling
from pymoo.optimize import minimize
assert pymoo.__version__=='0.5.0'
from tdfe.cost_ops import PermutationDuplicateElimination, ExactOrderedNonDominatedSorting
from pymoo.algorithms.moo.nsga2 import RankAndCrowdingSurvival

OUT=R.ROOT/'cache/cost'
SUITES=['iid_s0','iid_s1','iid_s2','generator_ambiegen','generator_frenetic','generator_freneticV','artifact1178']
TREATMENTS=['C_real','C_hat','C_road','C_const','C_real_jitter']
METRICS=['APFDc','TimeRecall10','CostTo10thFailure','Recall10']
GENS=1000; POP=100


def artifact_root():
    value = os.environ.get('TDFE_ARTIFACT')
    if not value:
        raise FileNotFoundError('Set TDFE_ARTIFACT to the SDC-Prioritizer datasets/fullroad directory (see README).')
    root = Path(value).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'TDFE_ARTIFACT is not a directory: {root}')
    return root


def artifact_csv():
    return artifact_root()/'BeamNG_AI/BeamNG_RF_1/BeamNG_RF_1_Complete.csv'


def pmx_fast(a,b,cut):
    mask=np.zeros(len(a),dtype=bool); mask[a[:cut]]=True
    return np.r_[a[:cut],b[~mask[b]]]


class PMX(Crossover):
    def __init__(self): super().__init__(2,1)
    def _do(self,problem,X,**kwargs):
        out=np.full((1,X.shape[1],X.shape[2]),-1,dtype=int)
        for i in range(X.shape[1]):
            a,b=X[:,i,:]; out[0,i]=pmx_fast(a,b,random.randint(0,len(a)-1))
        return out


@lru_cache(maxsize=1)
def upstream_mutation_class():
    """Load the mutation operator from the local SDC-Prioritizer checkout."""
    artifact = artifact_csv().parents[2]
    path = artifact.parent.parent / 'testPrioritization/mutation/HybridMut.py'
    if not path.is_file():
        raise FileNotFoundError(f"Mutation operator not found at {path}; set TDFE_ARTIFACT to the checkout's datasets/fullroad directory.")
    spec = spec_from_file_location('sdc_prioritizer_hybrid_mutation', path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.HybridMut


def hybrid_mutation():
    return upstream_mutation_class()()


class TPProblem(Problem):
    def __init__(self,distance,cost):
        n=len(cost); super().__init__(n_var=n,n_obj=2,n_constr=0,xl=0,xu=n)
        self.distance,self.cost=distance,cost; self.weights=1/np.arange(1,n)
    def _evaluate(self,x,out,*args,**kwargs):
        values=np.empty((len(x),2))
        for i,order in enumerate(x):
            values[i,0]=np.dot(self.cost[order[:-1]],self.weights)
            values[i,1]=-np.dot(self.distance[order[:-1],order[1:]],self.weights)
        out['F']=values


def cost_metrics(order,y,c):
    order=np.asarray(order); y=np.asarray(y); c=np.asarray(c,dtype=float); n=len(y); F=int(y.sum())
    assert np.array_equal(np.sort(order),np.arange(n)) and F>0 and c.sum()>0
    cc=np.r_[0.,np.cumsum(c[order])]; found=np.r_[0,np.cumsum(y[order])]
    k=int(np.searchsorted(cc[1:],.1*cc[-1],side='right'))
    positions=np.flatnonzero(y[order])
    supplementary = {f'TimeRecall{b}': float(found[int(np.searchsorted(cc[1:],b/100*cc[-1],side='right'))]/F) for b in [20,30]}
    supplementary['CostTo50thFailure'] = float(cc[positions[49]+1]) if F>=50 else None
    supplementary['APFD'] = 1-float((positions+1).sum())/(n*F)+1/(2*n)
    return dict(APFDc=float(np.trapz(found,cc)/(cc[-1]*F)),TimeRecall10=float(found[k]/F),
        CostTo10thFailure=float(cc[positions[9]+1]) if F>=10 else None,
        Recall10=float(y[order[:int(np.floor(.1*n))]].sum()/F),n=n,F=F,total_real_cost=float(cc[-1]),**supplementary)


def regressor():
    return HistGradientBoostingRegressor(max_iter=300,learning_rate=.06,max_leaf_nodes=31,random_state=0)


def diagnostics(c,chat):
    return dict(R2=float(r2_score(c,chat)),R2_log=float(r2_score(np.log(np.maximum(c,1e-6)),np.log(chat))),
        Spearman=float(spearmanr(c,chat).statistic),median_relative_error=float(np.median(np.abs(chat-c)/c)))


def distance_cache(name,Z):
    path=OUT/f'{name}__distance.npy'
    if path.exists(): return
    distance=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(Z),len(Z)))
    # Block-wise Euclidean distance to limit peak memory.
    for begin in range(0,len(Z),128):
        end=min(begin+128,len(Z))
        distance[begin:end]=np.sqrt(((Z[begin:end,None,:]-Z[None,:,:])**2).sum(-1)).astype(np.float32)
    distance.flush(); del distance


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if not artifact_csv().is_file():
        raise FileNotFoundError(artifact_csv())
    sd=np.load(R.ROOT/'data/prepared/sensodat.npz',allow_pickle=True)
    F18=np.load(R.ROOT/'data/prepared/sensodat_road_features.npz')['X']; F16=F18[:,:16]
    X,y,c=sd['X_spec'].astype(float),sd['y'].astype(int),sd['duration_s'].astype(float)
    masks={}
    for seed in range(3):
        rng=np.random.RandomState(seed); mask=np.zeros(len(y),dtype=bool)
        for label in (0,1):
            idx=np.flatnonzero(y==label); rng.shuffle(idx); mask[idx[:int(round(.25*len(idx)))]]=True
        masks[f'iid_s{seed}']=mask
    for g,name in enumerate(['ambiegen','frenetic','freneticV']): masks[f'generator_{name}']=sd['generator']==g
    info=[]
    for name in SUITES[:-1]:
        path=OUT/f'{name}.npz'
        if not path.exists():
            mask=masks[name]; source=np.flatnonzero(~mask); target=np.flatnonzero(mask)
            logs=np.log(np.maximum(c[source],1e-6)); oof=np.empty(len(source)); cv=KFold(5,shuffle=True,random_state=0)
            for train,test in cv.split(source): oof[test]=regressor().fit(X[source[train]],logs[train]).predict(X[source[test]])
            model=regressor().fit(X[source],logs); chat=np.exp(model.predict(X[target]))
            scaler=MinMaxScaler().fit(F16[source]); pca=PCA().fit(scaler.transform(F16[source])); Z=pca.transform(scaler.transform(F16[target]))
            np.savez_compressed(path,y=y[target],c_real=c[target],C_hat=chat,C_road=X[target,9],C_const=np.ones(len(target)),
                Z=Z,source_indices=source,target_indices=target)
            record=dict(suite=name,protocol='random25' if name.startswith('iid') else 'generator-heldout',n=len(target),F=int(y[target].sum()),
                cost_predictor_fit='source only',diversity_scaler='source only',
                source_cv_R2_log=float(r2_score(logs,oof)),**diagnostics(c[target],chat),
                AUROC_real=roc_auc_score(y[target],-c[target]), AUROC_pred=roc_auc_score(y[target],-chat))
            (OUT/f'{name}.json').write_text(json.dumps(record,indent=2),encoding='utf-8', newline='\n')
        z=np.load(path); distance_cache(name,z['Z']); info.append(json.loads((OUT/f'{name}.json').read_text(encoding='utf-8')))
        print(json.dumps(dict(prepared=name,n=len(z['y']))),flush=True)
    name='artifact1178'; path=OUT/f'{name}.npz'
    if not path.exists():
        csv_path=artifact_csv()
        with csv_path.open(newline='',encoding='utf-8') as stream:
            reader=csv.reader(stream); header=next(reader); rows=[r for r in reader if r]
        features=np.array([[float(v) for v in r[:16]] for r in rows]); costs=np.array([float(r[18]) for r in rows]); labels=np.array([int(r[19].lower().strip()=='unsafe') for r in rows])
        assert len(rows)==1178 and labels.sum()==312 and np.all(costs>0)
        max_span_diff=max(abs((datetime.fromisoformat(r[17])-datetime.fromisoformat(r[16])).total_seconds()-float(r[18])) for r in rows)
        assert max_span_diff<1
        assert header[1]=='road_distance'
        logs=np.log(costs); oof=np.empty(len(rows)); assignments=np.zeros(len(rows),dtype=int)
        cv=KFold(5,shuffle=True,random_state=0); membership=[]
        for train,test in cv.split(features):
            oof[test]=regressor().fit(features[train],logs[train]).predict(features[test]); assignments[test]+=1
            membership.append(dict(train=train.tolist(),test=test.tolist()))
        assert np.all(assignments==1)
        scaler=MinMaxScaler().fit(features); pca=PCA().fit(scaler.transform(features)); Z=pca.transform(scaler.transform(features))
        np.savez_compressed(path,y=labels,c_real=costs,C_hat=np.exp(oof),C_road=features[:,1],C_const=np.ones(len(rows)),Z=Z,target_indices=np.arange(len(rows)),source_indices=np.array([],dtype=int))
        record=dict(suite=name,protocol='original artifact',n=len(rows),F=int(labels.sum()),
            cost_predictor_fit='5-fold cross-fit',
            diversity_scaler='public suite features, original target-fit',
            artifact_sha256=R.digest(csv_path),duration_span_max_abs_diff=max_span_diff,
            crossfit_membership=membership,**diagnostics(costs,np.exp(oof)),
            AUROC_real=roc_auc_score(labels,-costs), AUROC_pred=roc_auc_score(labels,-np.exp(oof)))
        (OUT/f'{name}.json').write_text(json.dumps(record,indent=2),encoding='utf-8', newline='\n')
    z=np.load(path); distance_cache(name,z['Z']); info.append(json.loads((OUT/f'{name}.json').read_text(encoding='utf-8')))
    pd.DataFrame([{k:v for k,v in r.items() if k!='crossfit_membership'} for r in info]).to_csv(R.final_path('rq1_boundary','cost_predictor_diagnostics.csv'),index=False, lineterminator='\n')


def selftest():
    rng=np.random.RandomState(42)
    for _ in range(1000):
        n=int(rng.randint(5,60)); a,b=rng.permutation(n),rng.permutation(n); cut=int(rng.randint(n))
        reference=np.r_[a[:cut],[i for i in b if i not in a[:cut]]]
        assert np.array_equal(reference,pmx_fast(a,b,cut))
    n=300; costs=rng.uniform(1,20,n); distance=rng.uniform(size=(n,n)); problem=TPProblem(distance,costs)
    for _ in range(50):
        order=rng.permutation(n); out={}; problem._evaluate(np.array([order]),out)
        reference=np.array([sum(costs[j]/(i+1) for i,j in enumerate(order[:-1])),
            -sum(distance[j,order[i+1]]/(i+1) for i,j in enumerate(order[:-1]))])
        np.testing.assert_allclose(out['F'][0],reference,atol=1e-9,rtol=0)
    # Synthetic smoke test for pymoo API.
    Dsmall=np.sqrt(((rng.normal(size=(20,3))[:,None,:]-rng.normal(size=(20,3))[None,:,:])**2).sum(-1)).astype(np.float32)
    random.seed(0); np.random.seed(0)
    res=minimize(TPProblem(Dsmall,np.ones(20)),NSGA2(pop_size=100,sampling=get_sampling('perm_random'),crossover=PMX(),mutation=hybrid_mutation(),eliminate_duplicates=PermutationDuplicateElimination(),survival=RankAndCrowdingSurvival(nds=ExactOrderedNonDominatedSorting())),('n_gen',5),seed=0,verbose=False)
    assert len(res.X)>0 and all(np.array_equal(np.sort(order),np.arange(20)) for order in res.X)
    # Unequal costs distinguish midpoint-credit APFDc from endpoint credit.
    assert abs(cost_metrics([0,1],np.array([1,0]),np.array([2.,8.]))['APFDc']-.9)<1e-12
    print('Cost operators, objective, GA API and unequal-cost metric PASS',flush=True)


def run(task):
    suite,treatment,seed=task
    with threadpool_limits(limits=1):
        start=time.perf_counter(); data=np.load(OUT/f'{suite}.npz'); real=data['c_real']
        if treatment=='C_real_jitter':
            cost=real*np.exp(np.random.default_rng(seed).normal(0,.01,size=len(real)))
        elif treatment=='C_real': cost=real.copy()
        else: cost=data[treatment].copy()
        config=dict(stage='cost intervention',suite=suite,treatment=treatment,seed=seed,GA_generations=GENS,population=POP,
            pymoo='0.5.0',crossover='author PMX semantics',
            scheduling_cost_sha256=__import__('hashlib').sha256(cost.tobytes()).hexdigest(),
            input_sha256=R.digest(OUT/f'{suite}.npz'),diversity_distance_sha256=R.digest(OUT/f'{suite}__distance.npy'),
            evaluate_cost='unperturbed realized cost',stability_epsilon_sd=.01 if treatment=='C_real_jitter' else None)
        identity=f'{suite}__{treatment.replace(" ","_")}__s{seed}__{R.sha_config(config)[:12]}'
        path=R.ROOT/'results/cost'/(identity+'.json')
        if path.exists(): return json.loads(path.read_text(encoding='utf-8'))['row']
        distance=np.load(OUT/f'{suite}__distance.npy',mmap_mode='r')
        random.seed(seed); np.random.seed(seed)
        algorithm=NSGA2(pop_size=POP,sampling=get_sampling('perm_random'),crossover=PMX(),mutation=hybrid_mutation(),eliminate_duplicates=PermutationDuplicateElimination(),survival=RankAndCrowdingSurvival(nds=ExactOrderedNonDominatedSorting()))
        res=minimize(TPProblem(distance,cost),algorithm,('n_gen',GENS),seed=seed,save_history=False,verbose=False)
        normalized=MinMaxScaler().fit_transform(res.F); knee=int(np.argmin(np.sqrt(np.sum(normalized**2,axis=1))))
        order=res.X[knee].astype(int); commit=R.provenance()
        row=dict(suite=suite,treatment=treatment,seed=seed,**cost_metrics(order,data['y'],real),
            wall_seconds=time.perf_counter()-start,git_commit=commit,config_hash=R.sha_config(config),
            kernel_source_sha256=R.digest(R.ROOT/'tdfe/cost_ops.py'))
        path.parent.mkdir(parents=True,exist_ok=True); orderpath=path.with_suffix('.npz')
        np.savez_compressed(orderpath,order=order,pareto_F=res.F,knee_F=res.F[knee],target_indices=data['target_indices'],
            seed=seed,config_json=json.dumps(config,sort_keys=True),config_hash=row['config_hash'],git_commit=commit)
        row['order_path']=orderpath.relative_to(R.ROOT).as_posix()
        path.write_text(json.dumps(dict(row=row,config=config),indent=2),encoding='utf-8')
        return row


def report(seeds):
    rows=[json.loads(p.read_text(encoding='utf-8'))['row'] for p in (R.ROOT/'results/cost').glob('*.json')]
    frame=pd.DataFrame(rows)
    assert len(frame)==7*5*seeds and not frame.duplicated(['suite','treatment','seed']).any()
    for row in rows:
        data=np.load(OUT/f"{row['suite']}.npz"); saved=np.load(R.ROOT/row['order_path']); config=json.loads(str(saved['config_json']))
        assert R.sha_config(config)==row['config_hash']==str(saved['config_hash'])
        metrics=cost_metrics(saved['order'],data['y'],data['c_real'])
        for key,value in metrics.items():
            assert value is None and row[key] is None or value is not None and abs(value-row[key])<1e-9
    frame.to_csv(R.ROOT/'results/cost_runs.csv',index=False, lineterminator='\n')
    means=frame.groupby(['suite','treatment'])[METRICS].agg(['mean','median','min','max','std']).reset_index()
    means.columns=['_'.join(c).rstrip('_') if isinstance(c,tuple) else c for c in means.columns]
    means.to_csv(R.final_path('rq1_boundary','cost_intervention.csv'),index=False, lineterminator='\n')
    paired=[]
    for suite,sub in frame.groupby('suite'):
        for metric in METRICS:
            pivot=sub.pivot(index='seed',columns='treatment',values=metric)
            for treatment in TREATMENTS[1:]:
                diff=pivot['C_real']-pivot[treatment]
                stat,p=PA.safe_wilcoxon(pivot['C_real'],pivot[treatment])
                median,low,high=PA.bootstrap_median(diff)
                paired.append(dict(suite=suite,metric=metric,comparator=treatment,seeds=seeds,real_minus_other=float(diff.mean()),difference_p025=float(diff.quantile(.025)),difference_p975=float(diff.quantile(.975)),statistic=stat,p_raw=p,median_difference=median,median_bootstrap_ci_low=low,median_bootstrap_ci_high=high))
    tests=pd.DataFrame(paired); tests['p_holm']=np.nan
    for suite,sub in tests.groupby('suite'): tests.loc[sub.index,'p_holm']=PA.holm(sub.p_raw)
    tests.to_csv(R.final_path('rq1_boundary','cost_paired_tests.csv'),index=False, lineterminator='\n')
    suite_means=frame.groupby(['suite','treatment'])[METRICS].mean().reset_index()
    pooled=suite_means.groupby('treatment')[METRICS].agg(['median','min','max']); pooled.columns=['_'.join(c) for c in pooled.columns]
    pooled.to_csv(R.ROOT/'results/cost_pool_summary.csv', lineterminator='\n')
    checks=dict(status='PASS',suites=7,treatments=5,seeds=seeds,runs=len(frame),all_saved_orders_metrics_validated=True)
    (R.ROOT/'results/cost_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8', newline='\n')
    print(json.dumps(checks),flush=True)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['selftest','prepare','run','report','all']); parser.add_argument('--workers',type=int,default=4); parser.add_argument('--seeds',type=int,choices=[10,30],default=30); args=parser.parse_args()
    R.provenance()
    if args.stage in ('selftest','all'): selftest()
    if args.stage in ('prepare','all'): prepare()
    if args.stage in ('run','all'):
        tasks=[(suite,treatment,seed) for suite in SUITES for treatment in TREATMENTS for seed in range(args.seeds)]
        start=time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(run,t):t for t in tasks}
            for count,future in enumerate(as_completed(futures),1):
                future.result()
                print(json.dumps(dict(completed=count,total=len(tasks),elapsed_s=round(time.perf_counter()-start,1),last=futures[future])),flush=True)
    if args.stage in ('report','all'): report(args.seeds)

if __name__=='__main__': main()
