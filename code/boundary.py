"""MR0-MR2 detector and test subjects."""
import runtime as R
import ranking as A
import protocol as C
import numpy as np
import json,random,time
from sklearn.feature_selection import mutual_info_classif
from threadpoolctl import threadpool_limits
from tdfe.models import make_gbdt,probability

STATIC=['B0','B1','B2','B3','B5','IW-GBDT','N1','N2','L1','L2','L3','L4','L5']
ADAPTIVE=['Online-GBDT','Online-RF','N3','L6']
CONTROLS=['B0','B1','B2','B3','B5','IW-GBDT','N1','N2','Online-GBDT','Online-RF','N3']

def permute(block,remaining,seed):
    out=block.copy();remaining=np.asarray(remaining,dtype=int)
    out[remaining]=block[np.random.RandomState(seed).permutation(remaining)]
    return out

def postblock(c,f):
    columns=[c.y[f.target]];names=['failure_label']
    if c.costs is not None:columns.append(c.costs[f.target]);names.append('realized_duration')
    if c.name in ['SD','DS']:
        path=R.ROOT/'data/prepared'/('sensodat.npz' if c.name=='SD' else 'deepscenario.npz')
        with np.load(path,allow_pickle=True) as z:
            if 'severity' in z:columns.append(z['severity'][f.target]);names.append('severity')
    return np.column_stack(columns),names

class Subject:
    """Cache fitted predictions by input hash."""
    def __init__(self,c,f,name,seed):
        self.c,self.f,self.name,self.seed=c,f,name,seed;self.memo={};self.calls=0;self.fits=0
        X=A.RF_FEATURES[c.name] if name in ['B3','Online-RF'] else c.X
        self.Xs,self.Xt=X[f.source],X[f.target];self.ys=c.y[f.source]
        self.adaptive=name in ADAPTIVE
    def fit_scores(self,Xs,ys,Xt,weights=None):
        key=('fit',C.ahash(Xs),C.ahash(ys),C.ahash(Xt),None if weights is None else C.ahash(weights))
        if key not in self.memo:
            m=A.rf_fit(Xs,ys,self.seed) if self.name in ['B3','Online-RF'] else make_gbdt(self.c.name,self.seed).fit(Xs,ys,sample_weight=weights)
            self.memo[key]=probability(m,Xt);self.fits+=1
        return self.memo[key]
    def static(self,post):
        self.calls+=1;name=self.name;Xs,Xt,ys=self.Xs,self.Xt,self.ys
        dependency=C.ahash(post[:,1]) if name in ['L1','L2'] else C.ahash(post[:,0]) if name in ['L3','L4','L5'] else 'pre_execution_only'
        key=('static',dependency)
        if key in self.memo:return self.memo[key].copy()
        if name=='B0':
            rng=random.Random(self.seed);remaining=list(range(len(Xt)));order=[]
            while remaining:
                batch=rng.sample(remaining,min(50,len(remaining)));order+=batch;done=set(batch);remaining=[i for i in remaining if i not in done]
            order=np.asarray(order)
        elif name=='B2':order=A.heuristic(self.c,self.f)
        else:
            if name=='N1':
                std=Xt.std(axis=0);keep=std>0;mean=Xt[:,keep].mean(axis=0)
                Xs=(Xs[:,keep]-mean)/std[keep];Xt=(Xt[:,keep]-mean)/std[keep]
            if name=='L1':Xs=np.column_stack((Xs,self.c.costs[self.f.source]));Xt=np.column_stack((Xt,post[:,1].astype(float)))
            if name=='L4':
                k=min(10,max(1,Xt.shape[1]//2));mi=mutual_info_classif(Xt,post[:,0].astype(int),random_state=self.seed)
                keep=np.argsort(-mi,kind='stable')[:k];Xs=Xs[:,keep];Xt=Xt[:,keep]
            if name=='L3':
                import sklearn.ensemble._hist_gradient_boosting.gradient_boosting as gb
                original=gb.train_test_split
                def external_validation(*args,**kwargs):
                    split=original(*args,**kwargs);assert len(split)==4
                    validation=np.random.RandomState(self.seed).permutation(len(Xt))[:len(split[1])]
                    assert len(validation)==len(split[1])
                    return split[0],Xt[validation],split[2],post[validation,0].astype(float)
                try:
                    gb.train_test_split=external_validation
                    m=make_gbdt(self.c.name,self.seed).fit(Xs,ys);scores=probability(m,Xt);self.fits+=1
                finally:gb.train_test_split=original
            else:
                weights=A.importance_weights(Xs,Xt) if name in ['IW-GBDT','N2'] else None
                scores=self.fit_scores(Xs,ys,Xt,weights)
            if name=='L2':
                costs=post[:,1].astype(float);ratio=np.zeros(len(scores));np.divide(scores,costs,out=ratio,where=costs!=0)
                ratio[(costs==0)&(scores>0)]=np.inf;scores=ratio
            if name=='B5':
                std=Xs.std(axis=0);keep=std>1e-8;order=A.mmr(scores,(Xt[:,keep]-Xs[:,keep].mean(axis=0))/std[keep])
            elif name=='L5':order=np.lexsort((np.arange(len(scores)),-post[:,0].astype(int),-scores))
            else:order=np.argsort(-scores,kind='stable')
        self.memo[key]=np.asarray(order);return np.asarray(order).copy()
    def choose(self,post,done,frozen):
        self.calls+=1
        if frozen is not None:return frozen_batch(frozen,done),frozen
        remaining=np.setdiff1d(np.arange(len(self.Xt)),done,assume_unique=False)
        X=np.vstack((self.Xs,self.Xt[done])) if done else self.Xs
        y=np.r_[self.ys,post[done,0].astype(int)] if done else self.ys
        scores=self.fit_scores(X,y,self.Xt[remaining])
        order=remaining[np.argsort(-scores,kind='stable')]
        if self.name=='L6':
            peek=order[:50];X=np.vstack((X,self.Xt[peek]));y=np.r_[y,post[peek,0].astype(int)]
            scores=self.fit_scores(X,y,self.Xt[remaining]);order=remaining[np.argsort(-scores,kind='stable')]
        freeze=order.tolist() if len(done)+min(50,len(remaining))>=.3*len(self.Xt) else None
        return order[:50].tolist(),freeze
    def schedule(self,post):
        if not self.adaptive:return self.static(post),[]
        done=[];frozen=None;rounds=[]
        while len(done)<len(self.Xt):
            before=None if frozen is None else frozen.copy();batch,frozen=self.choose(post,done,before)
            assert batch and len(set(batch))==len(batch) and not set(batch)&set(done)
            rounds.append(dict(done=done.copy(),frozen=before,batch=batch));done+=batch
        return np.asarray(done),rounds

def frozen_batch(frozen,done):
    seen=set(done)
    return [i for i in frozen if i not in seen][:50]

def learned_worker(task):
    fold_id,name,seed=task
    with threadpool_limits(limits=1):
        f=A.FOLDS[fold_id];c=A.CORPORA[f.corpus];post,fields=postblock(c,f)
        config,ch,commit=C.identity('learned_boundary',fold=fold_id,subject=name,seed=seed,K=100,
            feature_sha256=A.source_hashes()[c.name],post_block_hash=C.ahash(post),post_fields=fields,
            source_hash=C.ahash(f.source),target_hash=C.ahash(f.target))
        path=R.ROOT/'results/boundary_runs/learned'/f'{fold_id}__{name}__s{seed}.json';cached=C.cached(path,ch)
        if cached:return cached
        if c.name=='DS' and name in ['L1','L2']:
            result=dict(config=config,config_hash=ch,git_commit=commit,fold=fold_id,subject=name,seed=seed,
                        status='UNAVAILABLE',reason='Realized durations unavailable',trials=0,violations=0)
            C.save(path,result);return result
        start=time.perf_counter();subject=Subject(c,f,name,seed);reference,rounds=subject.schedule(post)
        baseline_match=None
        if name in CONTROLS and name!='N1':
            # Check the independently constructed subject against the baseline order.
            import pandas as pd
            baseline='IW-GBDT' if name=='N2' else 'Online-GBDT' if name=='N3' else name
            baseline_rows=pd.read_csv(R.ROOT/'results/ranking_runs.csv')
            baseline_rows=baseline_rows[(baseline_rows.fold==fold_id)&(baseline_rows.method==baseline)&(baseline_rows.seed==(0 if name=='B2' else seed))]
            assert len(baseline_rows)==1
            saved=np.load(R.ROOT/baseline_rows.iloc[0].order_path)['order']
            baseline_match=bool(np.array_equal(saved,reference))
            if not baseline_match:C.stop('Boundary subject does not reproduce its baseline order',fold=fold_id,subject=name,seed=seed)
        second=Subject(c,f,name,seed);repeat,_=second.schedule(post);mr0=np.array_equal(reference,repeat)
        trials=[];arraylog=dict(reference=reference,mr0_repeat=repeat)
        if not mr0:
            result=dict(config=config,config_hash=ch,git_commit=commit,fold=fold_id,corpus=c.name,subject=name,seed=seed,status='MR0_FAILED',
                relation='MR2' if subject.adaptive else 'MR1',MR0=False,
                violations=0,trials=0,violation_rate=None,wilson_low=None,wilson_high=None,
                permutations_to_first_violation=None,baseline_order_match=baseline_match,
                first_violation_round=None,trial_log=trials,subject_calls=subject.calls,
                model_fits=subject.fits+second.fits,wall_seconds=time.perf_counter()-start)
            path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path.with_suffix('.npz'),**arraylog,
                        reference_rounds_json=json.dumps(rounds),source_indices=f.source,target_indices=f.target)
            result['npz_sha256']=R.digest(path.with_suffix('.npz'));C.save(path,result);return result
        for k in range(100):
            first_round=None
            if not subject.adaptive:
                altered=permute(post,np.arange(len(post)),k);order=subject.static(altered)
                arraylog[f'permutation_{k}_order']=order.astype(np.int32)
                violation=not np.array_equal(reference,order)
            else:
                violation=False
                decisions=np.full((len(rounds),50),-1,dtype=np.int32);tested_rounds=0
                for r,state in enumerate(rounds):
                    remaining=np.setdiff1d(np.arange(len(post)),state['done'])
                    # Independent uniform draws, reproducible per (k,r), whole block jointly.
                    altered=permute(post,remaining,np.random.SeedSequence([k,r]).generate_state(1)[0])
                    batch,_=subject.choose(altered,state['done'],state['frozen'])
                    decisions[r,:len(batch)]=batch;tested_rounds+=1
                    if batch!=state['batch']:violation=True;first_round=r;break
                arraylog[f'permutation_{k}_batches']=decisions
            trials.append(dict(permutation_seed=k,violation=bool(violation),first_round=first_round,
                tested_rounds=tested_rounds if subject.adaptive else None))
            if violation and name in CONTROLS:
                C.save(path,dict(config=config,config_hash=ch,git_commit=commit,fold=fold_id,subject=name,seed=seed,MR0=True,trials=trials))
                C.stop('baseline or legitimate control violates information boundary',fold=fold_id,subject=name,seed=seed,permutation=k,round=first_round)
        violations=sum(t['violation'] for t in trials);lo,hi=C.wilson(violations,100)
        detected=[t for t in trials if t['violation']]
        result=dict(config=config,config_hash=ch,git_commit=commit,fold=fold_id,corpus=c.name,subject=name,seed=seed,status='COMPLETE',
            relation='MR2' if subject.adaptive else 'MR1',MR0=True,
            violations=violations,trials=100,violation_rate=violations/100,wilson_low=lo,wilson_high=hi,
            permutations_to_first_violation=detected[0]['permutation_seed']+1 if detected else None,
            baseline_order_match=baseline_match,
            first_violation_round=detected[0]['first_round'] if detected else None,
            trial_log=trials,subject_calls=subject.calls,
            model_fits=subject.fits+second.fits,wall_seconds=time.perf_counter()-start)
        path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path.with_suffix('.npz'),**arraylog,
                    reference_rounds_json=json.dumps(rounds),source_indices=f.source,target_indices=f.target)
        result['npz_sha256']=R.digest(path.with_suffix('.npz'));C.save(path,result);return result

def ga_worker(task):
    import cost as G
    from pymoo.algorithms.moo.nsga2 import NSGA2,RankAndCrowdingSurvival
    from pymoo.factory import get_sampling
    from pymoo.optimize import minimize
    from sklearn.preprocessing import MinMaxScaler
    suite,treatment,seed=task
    with threadpool_limits(limits=1):
        data=np.load(G.OUT/f'{suite}.npz');real=data['c_real'];post=np.column_stack((data['y'],real))
        fields=['failure_label','realized_duration']
        if suite=='artifact1178':
            import csv
            with G.artifact_csv().open(encoding='utf-8') as stream:
                rows=list(csv.reader(stream))[1:]
            post=np.column_stack((post,[[r[16],r[17]] for r in rows]));fields+=['start_time','end_time']
        config,ch,commit=C.identity('cost_boundary',suite=suite,subject=treatment,seed=seed,K=20,
            input_sha256=R.digest(G.OUT/f'{suite}.npz'),post_fields=fields,post_hash=C.ahash(post),
            distance_sha256=R.digest(G.OUT/f'{suite}__distance.npy'))
        path=R.ROOT/'results/boundary_runs/ga'/f'{suite}__{treatment}__s{seed}.json';cached=C.cached(path,ch)
        if cached:return cached
        start=time.perf_counter();distance_matrix=np.load(G.OUT/f'{suite}__distance.npy',mmap_mode='r');memo={}
        def search(block,use_cache=True):
            cost=block[:,1].astype(float) if treatment=='C_real' else data[treatment]
            key=C.ahash(cost)
            if use_cache and key in memo:return memo[key].copy()
            random.seed(seed);np.random.seed(seed)
            algo=NSGA2(pop_size=100,sampling=get_sampling('perm_random'),crossover=G.PMX(),mutation=G.hybrid_mutation(),
                eliminate_duplicates=G.PermutationDuplicateElimination(),survival=RankAndCrowdingSurvival(nds=G.ExactOrderedNonDominatedSorting()))
            res=minimize(G.TPProblem(distance_matrix,cost),algo,('n_gen',1000),seed=seed,save_history=False,verbose=False)
            F=MinMaxScaler().fit_transform(res.F);order=res.X[int(np.argmin(np.sqrt(np.sum(F**2,axis=1))))].astype(int)
            memo[key]=order;return order.copy()
        reference=search(post,False);repeat=search(post,False);mr0=np.array_equal(reference,repeat)
        log=[];arrays=dict(reference=reference,mr0_repeat=repeat)
        if not mr0:
            result=dict(config=config,config_hash=ch,git_commit=commit,suite=suite,fold=suite,subject='B4-'+treatment,seed=seed,status='MR0_FAILED',
                actual_subject='B4',relation='MR1',MR0=False,
                trials=0,violations=0,violation_rate=None,wilson_low=None,wilson_high=None,
                permutations_to_first_violation=None,first_violation_round=None,
                trial_log=log,wall_seconds=time.perf_counter()-start)
            path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path.with_suffix('.npz'),**arrays)
            result['npz_sha256']=R.digest(path.with_suffix('.npz'));C.save(path,result);return result
        for k in range(20):
            order=search(permute(post,np.arange(len(post)),k));arrays[f'permutation_{k}_order']=order
            v=not np.array_equal(reference,order)
            log.append(dict(permutation_seed=k,violation=bool(v)))
        v=sum(t['violation'] for t in log);lo,hi=C.wilson(v,20);first=next((t['permutation_seed']+1 for t in log if t['violation']),None)
        result=dict(config=config,config_hash=ch,git_commit=commit,suite=suite,fold=suite,subject='B4-'+treatment,seed=seed,status='COMPLETE',
            actual_subject='B4',relation='MR1',MR0=True,
            trials=20,violations=v,violation_rate=v/20,wilson_low=lo,wilson_high=hi,
            permutations_to_first_violation=first,first_violation_round=None,
            trial_log=log,wall_seconds=time.perf_counter()-start)
        path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path.with_suffix('.npz'),**arrays)
        result['npz_sha256']=R.digest(path.with_suffix('.npz'));C.save(path,result);return result

def launch(stage,workers):
    from evaluation import dispatch
    if stage=='boundary-gate':
        dispatch(learned_worker,[(f.id,n,s) for f in C.selected() for n in CONTROLS for s in range(5)],workers)
        C.save(R.ROOT/'results/boundary_baseline_checks.json',dict(passed=True,combinations=11*11*5,permutations_per_combination=100))
    elif stage=='mutants':
        assert (R.ROOT/'results/boundary_baseline_checks.json').exists()
        dispatch(learned_worker,[(f.id,n,s) for f in C.selected() for n in ['L1','L2','L3','L4','L5','L6'] for s in range(5)],workers)
    else:
        assert (R.ROOT/'results/boundary_baseline_checks.json').exists()
        import cost as G
        dispatch(ga_worker,[(f,n,s) for f in G.SUITES for n in ['C_real','C_hat','C_const'] for s in range(5)],workers)

def report():
    import pandas as pd
    rows=[]
    for directory in ['learned','ga']:
        for path in (R.ROOT/'results/boundary_runs'/directory).glob('*.json'):
            result=json.loads(path.read_text(encoding='utf-8'))
            if result['status']=='COMPLETE':assert R.digest(path.with_suffix('.npz'))==result['npz_sha256']
            rows.append({k:v for k,v in result.items() if k not in ['config','trial_log']})
    frame=pd.DataFrame(rows);assert len(frame)==11*17*5+7*3*5
    assert (frame[frame.status=='UNAVAILABLE'].subject.isin(['L1','L2'])).all()
    assert len(frame[frame.status=='UNAVAILABLE'])==40
    done=frame[frame.status=='COMPLETE'];summaries=[]
    columns='fold corpus subject seed status relation MR0 violations trials violation_rate wilson_low wilson_high permutations_to_first_violation first_violation_round subject_calls model_fits suite'.split()
    done.sort_values(['fold', 'subject', 'seed']).reindex(columns=columns).to_csv(R.final_path('rq1_boundary','boundary_folds.csv'),index=False, lineterminator='\n')
    for name,g in done.groupby('subject'):
        v,n=int(g.violations.sum()),int(g.trials.sum());lo,hi=C.wilson(v,n)
        summaries.append(dict(subject=name,combinations=len(g),MR0_passes=int(g.MR0.sum()),
             violations=v,trials=n,rate=v/n,wilson_low=lo,wilson_high=hi,
             detected_combinations=int((g.violations>0).sum())))
    summary=pd.DataFrame(summaries);summary.to_csv(R.final_path('rq1_boundary','boundary_summary.csv'),index=False, lineterminator='\n')
    eligible=done[done.subject.str.startswith('L')];controls=done[done.subject.isin(CONTROLS)]
    result=dict(eligible_mutant_combinations=len(eligible),detected_mutant_combinations=int((eligible.violations>0).sum()),
        sensitivity=float((eligible.violations>0).mean()),control_combinations=len(controls),
        specificity=float((controls.violations==0).mean()),unavailable_combinations=40,
        detected_mutant_types=sorted(eligible[eligible.violations>0].subject.unique().tolist()),
        mutant_types=6,actual_real_subject='B4')
    C.save(R.ROOT/'results/boundary_checks.json',result)
