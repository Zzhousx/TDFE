"""Aggregate deployment rankings and feedback results."""
import runtime as R
import ranking as A
import itertools
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.stats import kendalltau,wilcoxon,PermutationMethod

METRICS=['NormalizedRecall@10','APFD']
LABELS={'SD':'SensoDat','DS':'DeepScenario','TR':'TRAVEL'}
ONLINE=['Online-GBDT','Online-RF']


def feedback_baseline(method):
    return 'B3' if method == 'Online-RF' else 'B1'


def validate():
    A.initialize(); frames=[]; config_hashes=[]; order_hashes=[]; input_hashes=A.source_hashes()
    for p in sorted((R.ROOT/'results/runs/ranking').glob('*.parquet')):
        row=pd.read_parquet(p).iloc[0].to_dict(); fold=A.FOLDS[row['fold']]; c=A.CORPORA[fold.corpus]
        orderpath=R.ROOT/row['order_path']; saved=np.load(orderpath)
        config=json.loads(str(saved['config_json']))
        assert R.sha_config(dict(config,batch_size=50))==row['config_hash']==str(saved['config_hash'])
        assert row['seed']==int(saved['seed'])==row['training_seed']==config['training_seed']
        assert row['git_commit']==str(saved['git_commit'])
        assert config['feature_hash']==input_hashes[fold.corpus]
        assert config['stage']=='count-budget ranking' and config['count_only']
        assert config['method']==row['method'] and config['fold']==fold.id
        assert np.array_equal(saved['target_indices'],fold.target) and np.array_equal(saved['source_indices'],fold.source)
        order=saved['order']; assert np.array_equal(np.sort(order),np.arange(len(fold.target)))
        metrics=R.count_metrics(SimpleNamespace(y_T=c.y[fold.target]),order)
        for key,value in metrics.items():
            if value is None: assert pd.isna(row[key])
            elif isinstance(value,(bool,np.bool_)): assert bool(value)==bool(row[key]),(fold.id,key)
            else: assert abs(value-row[key])<1e-12,(fold.id,key)
        times=saved['round_seconds']; assert len(times)==int(np.ceil(len(order)/50)) and np.isfinite(times).all() and np.all(times>=0)
        assert abs(float(times.sum())-row['scheduler_total_s'])<1e-9
        assert abs(float(times.mean())-row['scheduler_mean_s'])<1e-9
        assert abs(float(times.max())-row['scheduler_max_s'])<1e-9
        config_hashes.append(row['config_hash']); order_hashes.append(R.digest(orderpath)); frames.append(row)
    frame=pd.DataFrame(frames); assert not frame.duplicated(['fold','method','seed']).any()
    expected={(f.id,m,int(s)) for f in A.FOLDS.values() for m in A.METHODS for s in A.seeds(f,m)}
    actual=set(frame[['fold','method','seed']].itertuples(index=False,name=None))
    assert expected==actual,(len(expected),len(actual),list(expected-actual)[:5])
    result=dict(status='PASS',validated_orders=len(frame),expected_orders=len(expected),folds=108,
        all_permutations_metrics_seeds_hashes_commits_checked=True,
        aggregate_input_hash=R.sha_config(dict(config_hashes=config_hashes,order_hashes=order_hashes)),git_commit=R.provenance())
    frame.to_csv(R.ROOT/'results/ranking_runs.csv',index=False, lineterminator='\n')
    (R.ROOT/'results/ranking_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8', newline='\n')
    return frame,result


def bootstrap_median(values):
    values=np.asarray(values,dtype=float); values=values[np.isfinite(values)]
    if not len(values): return (None,None,None)
    rng=np.random.default_rng(0)
    boot=np.median(rng.choice(values,size=(10000,len(values)),replace=True),axis=1)
    return float(np.median(values)),float(np.quantile(boot,.025)),float(np.quantile(boot,.975))


def safe_wilcoxon(x,y):
    difference=np.asarray(x)-np.asarray(y)
    if np.all(difference==0): return 0.,1.
    # Paired Wilcoxon test with permutation p-values.
    result=wilcoxon(difference,alternative='two-sided',zero_method='wilcox',
                   method=PermutationMethod(n_resamples=100000,batch=1000,random_state=0))
    return float(result.statistic),float(result.pvalue)


def holm(pvalues):
    pvalues=np.asarray(pvalues); order=np.argsort(pvalues); n=len(pvalues)
    corrected=np.maximum.accumulate((n-np.arange(n))*pvalues[order]); result=np.empty(n)
    result[order]=np.minimum(corrected,1); return result


def analyze(frame):
    fold_means=frame.groupby(['corpus','axis','fold','method'])[METRICS].mean().reset_index()
    fold_means.to_csv(R.final_path('rq2_deployment','deployment_fold_means.csv'),index=False, lineterminator='\n')
    gaps=[]; rankings=[]; flips=[]; tau_rows=[]
    for corpus,sub in fold_means.groupby('corpus'):
        method_set=[m for m in A.METHODS if m!='Online-GBDT-w5']
        random=sub[sub.axis=='random'].pivot(index='fold',columns='method',values=METRICS)
        assert len(random)==10
        for metric in METRICS:
            random_scores=random[metric].mean()
            random_ranks=random_scores[method_set].rank(ascending=False,method='average')
            for m in method_set: rankings.append(dict(corpus=corpus,axis='random',metric=metric,method=m,score=random_scores[m],rank=random_ranks[m],folds=10,kendall_tau_b=1.))
            for axis,axis_sub in sub[sub.axis!='random'].groupby('axis'):
                scores=axis_sub.groupby('method')[metric].mean()
                per_fold=axis_sub.pivot(index='fold',columns='method',values=metric)
                ranks=scores[method_set].rank(ascending=False,method='average')
                tau=float(kendalltau(random_ranks,ranks,variant='b').statistic)
                for m in method_set:
                    gaps.append(dict(corpus=corpus,axis=axis,metric=metric,method=m,axis_mean=scores[m],random_mean=random_scores[m],gap=random_scores[m]-scores[m],axis_folds=len(per_fold),random_folds=10))
                for m in method_set: rankings.append(dict(corpus=corpus,axis=axis,metric=metric,method=m,score=scores[m],rank=ranks[m],folds=len(per_fold),kendall_tau_b=tau))
                n_flips=n_supported=0
                for m1,m2 in itertools.permutations(method_set,2):
                    if random_scores[m1]>random_scores[m2] and scores[m1]<scores[m2]:
                        n_flips+=1; random_wins=int((random[metric][m1]>random[metric][m2]).sum())
                        axis_wins=int((per_fold[m2]>per_fold[m1]).sum())
                        required=int(np.ceil(.8*len(per_fold))) if len(per_fold)>=5 else len(per_fold)
                        supported=bool(random_wins>=9 and axis_wins>=required); n_supported+=supported
                        flips.append(dict(corpus=corpus,axis=axis,metric=metric,m1=m1,m2=m2,random_m1=random_scores[m1],random_m2=random_scores[m2],axis_m1=scores[m1],axis_m2=scores[m2],random_wins=random_wins,axis_wins=axis_wins,axis_required=required,axis_folds=len(per_fold),supported=supported))
                tau_rows.append(dict(corpus=corpus,axis=axis,metric=metric,kendall_tau_b=tau,flips=n_flips,supported_flips=n_supported))
    gap_frame=pd.DataFrame(gaps); ranking_frame=pd.DataFrame(rankings)
    flip_frame=pd.DataFrame(flips,columns=['corpus','axis','metric','m1','m2','random_m1','random_m2','axis_m1','axis_m2','random_wins','axis_wins','axis_required','axis_folds','supported'])
    tau_frame=pd.DataFrame(tau_rows)
    gap_frame.to_csv(R.final_path('rq2_deployment','deployment_gaps.csv'),index=False, lineterminator='\n'); ranking_frame.to_csv(R.final_path('rq2_deployment','deployment_ranks.csv'),index=False, lineterminator='\n')
    flip_frame.to_csv(R.final_path('rq2_deployment','ranking_reversals.csv'),index=False, lineterminator='\n'); tau_frame.to_csv(R.final_path('rq2_deployment','ranking_reversals_summary.csv'),index=False, lineterminator='\n')
    recovery=[]; summary=[]; tests=[]; small=[]
    metric='NormalizedRecall@10'
    for corpus,sub in fold_means.groupby('corpus'):
        random_means = sub[sub.axis == 'random'].groupby('method')[metric].mean()
        for axis,axis_sub in sub.groupby('axis'):
            pivot=axis_sub.pivot(index='fold',columns='method',values=metric)
            for method in ONLINE:
                base_method = feedback_baseline(method)
                random_base = float(random_means[base_method])
                if axis!='random':
                    for fold,values in pivot.iterrows():
                        den=random_base-values[base_method]; num=values[method]-values[base_method]; valid=den>=.02
                        recovery.append(dict(corpus=corpus,axis=axis,fold=fold,method=method,baseline_method=base_method,baseline=values[base_method],online=values[method],baseline_random=random_base,denominator=den,R=num/den if valid else None,reason='' if valid else 'denominator < 0.02',below_baseline=bool(num<0)))
                if len(pivot)>=5:
                    for test_metric in METRICS:
                        testpivot=axis_sub.pivot(index='fold',columns='method',values=test_metric)
                        statistic,pvalue=safe_wilcoxon(testpivot[method],testpivot[base_method])
                        tests.append(dict(corpus=corpus,axis=axis,method=method,baseline_method=base_method,metric=test_metric,folds=len(pivot),statistic=statistic,p_raw=pvalue,mean_difference=float((testpivot[method]-testpivot[base_method]).mean())))
                elif axis!='random':
                    for fold,values in pivot.iterrows():
                        rows=frame[(frame.fold==fold)&frame.method.isin([method,base_method])]
                        paired=rows.pivot(index='seed',columns='method',values=metric)
                        difference=paired[method]-paired[base_method]
                        small.append(dict(corpus=corpus,axis=axis,fold=fold,method=method,baseline_method=base_method,baseline=values[base_method],online=values[method],difference=float(difference.mean()),seed_difference_p025=float(difference.quantile(.025)),seed_difference_p975=float(difference.quantile(.975)),seeds=len(paired)))
    recovery_frame=pd.DataFrame(recovery)
    for (corpus,axis,method),sub in recovery_frame.groupby(['corpus','axis','method']):
        median,low,high=bootstrap_median(sub.R)
        summary.append(dict(corpus=corpus,axis=axis,method=method,baseline_method=feedback_baseline(method),valid_folds=int(sub.R.notna().sum()),total_folds=len(sub),median_R=median,ci_low=low,ci_high=high,below_baseline=int(sub.below_baseline.sum())))
    for method,sub in recovery_frame.groupby('method'):
        median,low,high=bootstrap_median(sub.R)
        summary.append(dict(corpus='ALL',axis='overall',method=method,baseline_method=feedback_baseline(method),valid_folds=int(sub.R.notna().sum()),total_folds=len(sub),median_R=median,ci_low=low,ci_high=high,below_baseline=int(sub.below_baseline.sum())))
    tests_frame=pd.DataFrame(tests); tests_frame['p_holm']=holm(tests_frame.p_raw)
    recovery_frame.to_csv(R.final_path('rq4_feedback','feedback_folds.csv'),index=False, lineterminator='\n')
    summary_frame=pd.DataFrame(summary); summary_frame.to_csv(R.final_path('rq4_feedback','feedback_summary.csv'),index=False, lineterminator='\n')
    tests_frame.to_csv(R.final_path('rq4_feedback','feedback_paired_tests.csv'),index=False, lineterminator='\n'); pd.DataFrame(small).to_csv(R.ROOT/'results/feedback_seed_intervals.csv',index=False, lineterminator='\n')
    return gap_frame,ranking_frame,flip_frame,tau_frame,summary_frame,tests_frame






def main():
    frame, _ = validate()
    analyze(frame)
    rows = []
    for fold in A.FOLDS.values():
        corpus = A.CORPORA[fold.corpus]
        rows.append(dict(fold=fold.id, corpus=fold.corpus, axis=fold.axis, group=fold.group,
                         n=len(fold.target), F=int(corpus.y[fold.target].sum()),
                         n_source=len(fold.source), F_source=int(corpus.y[fold.source].sum()),
                         Ceiling10=min(1.0, int(.1*len(fold.target))/max(1,int(corpus.y[fold.target].sum())))))
    pd.DataFrame(rows).to_csv(R.final_path('rq2_deployment','fold_summary.csv'),index=False, lineterminator='\n')

if __name__ == '__main__':
    main()
