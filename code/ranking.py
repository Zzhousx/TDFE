"""Count-budget prioritization across random and named-source splits."""
import runtime as R
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import time
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from tdfe.data import load_corpora, make_folds
from tdfe.models import make_gbdt, make_rf, probability
from tdfe.replay import Campaign, OfflineScheduler, RandomScheduler, count_metrics, replay

METHODS=['B0','B1','B2','B3','B5','IW-GBDT','Online-GBDT','Online-RF','Online-GBDT-w5']
LEARNED=[m for m in METHODS if m not in ('B0','B2')]
EXPECTED={('SD','campaign'):14,('SD','generator'):3,('DS','road'):4,('DS','environment'):4,
          ('DS','strategy'):3,('DS','reward'):3,('DS','execution_index'):4,
          ('TR','generator'):4,('TR','configuration'):5,('TR','experiment'):34}
CORPORA=None; FOLDS=None; RF_FEATURES=None


def seeds(fold,method):
    return range(30) if method=='B0' else [0] if method=='B2' else [int(fold.group)] if fold.axis=='random' else range(5)


def source_hashes():
    return {name:R.digest(R.ROOT/'data/prepared'/path) for name,path in {
        'SD':'sensodat.npz','DS':'deepscenario_features_clean.npz','TR':'travel.npz'}.items()}




def initialize():
    global CORPORA,FOLDS,RF_FEATURES
    CORPORA=load_corpora(); FOLDS={f.id:f for f in make_folds(CORPORA)}
    sd=np.load(R.ROOT/'data/prepared/sensodat_road_features.npz')
    assert np.array_equal(sd['row_indices'],np.arange(len(CORPORA['SD'].y)))
    RF_FEATURES={'SD':sd['X'],'TR':np.load(R.ROOT/'data/prepared/travel.npz')['F18'],'DS':CORPORA['DS'].X}


def rf_fit(X,y,seed):
    """B3 minority upsampling, including original concatenation order."""
    rng=np.random.RandomState(seed); passing=np.flatnonzero(y==0).tolist(); failing=np.flatnonzero(y==1).tolist()
    if not passing or not failing:
        return make_rf(seed).fit(X,y)
    if len(passing)>len(failing):
        failing=rng.choice(failing,len(passing)-len(failing),replace=True).tolist()+failing
    elif len(failing)>len(passing):
        passing=rng.choice(passing,len(failing)-len(passing),replace=True).tolist()+passing
    indices=np.array(passing+failing)
    return make_rf(seed).fit(X[indices],y[indices])


def raw_prior(corpus,fold,seed):
    path=R.ROOT/'cache/ranking_scores'/f'{fold.id}__s{seed}.npz'
    if path.exists():
        z=np.load(path); assert np.array_equal(z['source_indices'],fold.source) and np.array_equal(z['target_indices'],fold.target)
        return z['raw']
    start=time.perf_counter()
    model=make_gbdt(corpus.name,seed).fit(corpus.X[fold.source],corpus.y[fold.source])
    raw=probability(model,corpus.X[fold.target]); path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,raw=raw,source_indices=fold.source,target_indices=fold.target,
        seed=seed,git_commit=R.provenance(),setup_s=time.perf_counter()-start)
    return raw


def mmr(risk,Z):
    n=len(risk); r=(risk-risk.min())/max(np.ptp(risk),1e-12)
    order=np.empty(n,dtype=int); chosen=np.zeros(n,dtype=bool)
    first=int(np.argmax(r)); order[0]=first; chosen[first]=True
    d2=np.sum((Z-Z[first])**2,axis=1); med=np.median(d2[d2>0]) if np.any(d2>0) else 1.
    maxsim=np.exp(-d2/max(med,1e-12))
    for t in range(1,n):
        score=.5*r-.5*maxsim; score[chosen]=-np.inf
        j=int(np.argmax(score)); order[t]=j; chosen[j]=True
        np.maximum(maxsim,np.exp(-np.sum((Z-Z[j])**2,axis=1)/max(med,1e-12)),out=maxsim)
    return order


def importance_weights(Xs,Xt):
    X=np.vstack((Xs,Xt)); sd=X.std(axis=0); keep=sd>0
    Z=(X[:,keep]-X[:,keep].mean(axis=0))/sd[keep]
    domain=LogisticRegression(C=1,max_iter=1000,class_weight='balanced',random_state=0).fit(Z,np.r_[np.zeros(len(Xs)),np.ones(len(Xt))])
    log_odds=domain.decision_function(Z[:len(Xs)])
    weights=np.exp(log_odds-logsumexp(log_odds)+np.log(len(Xs)))
    return np.clip(weights,.1,10)


def heuristic(corpus,fold):
    X=corpus.X[fold.target]
    if corpus.name=='SD': return np.lexsort((X[:,9],-X[:,24]))
    if corpus.name=='TR': return np.lexsort((X[:,1],-X[:,11]))
    # Original DS columns 56/37 become 45/26 after removal of columns 9-19.
    return np.lexsort((X[:,26],X[:,45]))


class FeedbackScheduler:
    def __init__(self,corpus,seed,kind='GBDT',weight=1,initial_scores=None):
        self.corpus,self.seed,self.kind,self.weight=corpus,seed,kind,weight
        self.frozen_order=None; self.initial_scores=initial_scores

    def select(self,state,rng):
        done=set(state.executed)
        if self.frozen_order is not None:
            return [i for i in self.frozen_order if i not in done][:state.b]
        Xt=np.asarray(state.X_T); Xs=np.asarray(state.X_S); ys=np.asarray(state.y_S)
        if not done and self.initial_scores is not None:
            scores=self.initial_scores.copy(); remaining=np.arange(len(Xt))
        else:
            X=np.vstack((Xs,Xt[list(state.executed)])) if done else Xs
            y=np.r_[ys,state.y] if done else ys
            if self.kind=='RF':
                model=rf_fit(X,y,self.seed)
            else:
                model=make_gbdt(self.corpus,self.seed)
                if done and self.weight!=1:
                    model.fit(X,y,sample_weight=np.r_[np.ones(len(ys)),np.full(len(done),self.weight)])
                else: model.fit(X,y)
            remaining=np.array([i for i in range(len(Xt)) if i not in done])
            scores=probability(model,Xt[remaining])
        order=remaining[np.argsort(-scores,kind='stable')].tolist()
        if len(done)+min(state.b,len(remaining))>=.3*len(Xt): self.frozen_order=order
        return order[:state.b]


def run_one(corpus,fold,method,seed,hashes):
    config=dict(stage='count-budget ranking',method=method,fold=fold.id,training_seed=seed,
        count_only=True,feature_hash=hashes[corpus.name],implementation_sha256=R.provenance(),
        classifier='minority-upsampled RF100' if method in ('B3','Online-RF') else 'B1 GBDT',
        RF_features='scissor18 adapted road polyline' if corpus.name=='SD' else 'scissor18 original' if corpus.name=='TR' else 'cleaned 52-feature DS extension',
        online_weight=5 if method=='Online-GBDT-w5' else 1,freeze='freeze at 30% of campaign',
        mmr_lambda=.5,tie_rule='stable target row index')
    identity=f'{fold.id}__{method}__s{seed}__{R.sha_config(config)[:12]}'
    path=R.ROOT/'results/runs/ranking'/(identity+'.parquet')
    if path.exists(): return pd.read_parquet(path).iloc[0].to_dict()
    start=time.perf_counter(); Xs,Xt=corpus.X[fold.source],corpus.X[fold.target]
    # The replay state for count methods contains no realized cost at any time.
    count_corpus=replace(corpus,costs=None)
    campaign=R.campaign(count_corpus,fold)
    if method=='B0': scheduler=RandomScheduler()
    elif method=='B2': scheduler=OfflineScheduler(heuristic(corpus,fold).tolist())
    elif method in ('B1','B5','Online-GBDT','Online-GBDT-w5'):
        raw=raw_prior(corpus,fold,seed)
        if method=='B1': scheduler=OfflineScheduler(np.argsort(-raw,kind='stable').tolist())
        elif method=='B5':
            sd=Xs.std(axis=0); keep=sd>1e-8
            Z=(Xt[:,keep]-Xs[:,keep].mean(axis=0))/sd[keep]
            scheduler=OfflineScheduler(mmr(raw,Z).tolist())
        else: scheduler=FeedbackScheduler(corpus.name,seed,weight=config['online_weight'],initial_scores=raw)
    elif method in ('B3','Online-RF'):
        F=RF_FEATURES[corpus.name]
        campaign=R.campaign(replace(count_corpus,X=F),fold)
        if method=='B3':
            scores=probability(rf_fit(F[fold.source],corpus.y[fold.source],seed),F[fold.target])
            scheduler=OfflineScheduler(np.argsort(-scores,kind='stable').tolist())
        else: scheduler=FeedbackScheduler(corpus.name,seed,kind='RF')
    elif method=='IW-GBDT':
        w=importance_weights(Xs,Xt)
        model=make_gbdt(corpus.name,seed).fit(Xs,corpus.y[fold.source],sample_weight=w)
        scheduler=OfflineScheduler(np.argsort(-probability(model,Xt),kind='stable').tolist())
    else: raise ValueError(method)
    setup_s=time.perf_counter()-start; commit=R.provenance()
    result=replay(campaign,scheduler,seed=seed,config=config,git_commit=commit)
    row=dict(count_metrics(campaign,result.order),fold=fold.id,corpus=corpus.name,axis=fold.axis,group=fold.group,
        method=method,seed=seed,training_seed=seed,config_hash=result.config_hash,git_commit=commit,
        setup_s=setup_s,scheduler_total_s=float(sum(result.round_seconds)),scheduler_mean_s=float(np.mean(result.round_seconds)),
        scheduler_max_s=float(max(result.round_seconds)),wall_seconds=time.perf_counter()-start)
    orderpath=R.ROOT/'results/orders/ranking'/(identity+'.npz'); orderpath.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(orderpath,order=np.array(result.order),round_seconds=result.round_seconds,
        target_indices=fold.target,source_indices=fold.source,seed=seed,config_hash=result.config_hash,
        git_commit=commit,config_json=json.dumps(config,sort_keys=True))
    row['order_path']=orderpath.relative_to(R.ROOT).as_posix()
    path.parent.mkdir(parents=True,exist_ok=True); temp=path.with_suffix('.tmp.parquet')
    pd.DataFrame([row]).to_parquet(temp,index=False); temp.replace(path)
    return row


def worker(task):
    fold_id,method,seed,hashes=task
    with threadpool_limits(limits=1):
        fold=FOLDS[fold_id]
        return run_one(CORPORA[fold.corpus],fold,method,seed,hashes)


def dispatch(tasks,workers):
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        futures={pool.submit(worker,t):t for t in tasks}
        for count,future in enumerate(as_completed(futures),1):
            future.result()
            if count%10==0 or count==len(tasks): print(json.dumps(dict(completed=count,total=len(tasks),elapsed_s=round(time.perf_counter()-start,1),last_task=futures[future][:3])),flush=True)




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['all', 'offline', 'online'])
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--fold', help='Run a single fold')
    args = parser.parse_args()
    initialize()
    hashes = source_hashes()
    methods = METHODS if args.stage == 'all' else [
        method for method in METHODS if method.startswith('Online-') == (args.stage == 'online')
    ]
    folds = [FOLDS[args.fold]] if args.fold else FOLDS.values()
    tasks = [(fold.id, method, int(seed), hashes) for fold in folds
             for method in methods for seed in seeds(fold, method)]
    tasks.sort(key=lambda task: (task[1].startswith('Online-'), len(FOLDS[task[0]].target)), reverse=True)
    dispatch(tasks, args.workers)

if __name__ == '__main__':
    main()
