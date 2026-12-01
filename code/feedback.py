"""Feedback evaluation with budget-scaled batches."""
import runtime as R
import ranking as A
import ranking_analysis as PA
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import time
from types import SimpleNamespace
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

METHODS = ['Online-GBDT', 'Online-GBDT-w5', 'Online-RF']




def recovery_tables(frame, baseline, prefix):
    metric = 'NormalizedRecall@10'; rows = []; summary = []
    random = baseline[baseline.axis == 'random'].groupby(['corpus', 'method'])[metric].mean()
    offline = baseline.set_index(['fold', 'method'])[metric]
    for row in frame[frame.axis != 'random'].to_dict('records'):
        base_method = PA.feedback_baseline(row['method'])
        base = float(offline.loc[(row['fold'], base_method)])
        random_base = float(random.loc[(row['corpus'], base_method)])
        denominator = random_base - base
        difference = row[metric] - base
        rows.append(dict(corpus=row['corpus'], axis=row['axis'], fold=row['fold'], method=row['method'],
                         batch_size=row.get('batch_size', 50), baseline_method=base_method, baseline=base, online=row[metric],
                         baseline_random=random_base, denominator=denominator,
                         R=difference / denominator if denominator >= .02 else None,
                         reason='' if denominator >= .02 else 'denominator < 0.02', below_baseline=difference < 0))
    values = pd.DataFrame(rows)
    for keys, sub in values.groupby(['corpus', 'axis', 'method']):
        median, low, high = PA.bootstrap_median(sub.R)
        summary.append(dict(corpus=keys[0], axis=keys[1], method=keys[2], baseline_method=PA.feedback_baseline(keys[2]), valid_folds=int(sub.R.notna().sum()),
                            total_folds=len(sub), median_R=median, ci_low=low, ci_high=high, below_baseline=int(sub.below_baseline.sum())))
    for method, sub in values.groupby('method'):
        median, low, high = PA.bootstrap_median(sub.R)
        summary.append(dict(corpus='ALL', axis='overall', method=method, baseline_method=PA.feedback_baseline(method), valid_folds=int(sub.R.notna().sum()),
                            total_folds=len(sub), median_R=median, ci_low=low, ci_high=high, below_baseline=int(sub.below_baseline.sum())))
    values.to_csv(R.final_path('rq4_feedback',f'{prefix}_recovery.csv'), index=False, lineterminator='\n')
    pd.DataFrame(summary).to_csv(R.final_path('rq4_feedback',f'{prefix}_recovery_summary.csv'), index=False, lineterminator='\n')
    return values, pd.DataFrame(summary)




def batch_size(n):
    return min(50, max(1, int(np.floor(.1 * n / 5))))


def sensitivity_worker(task):
    fold_id, method, seed, hashes = task
    with threadpool_limits(limits=1):
        fold = A.FOLDS[fold_id]; c = A.CORPORA[fold.corpus]; b = batch_size(len(fold.target)); assert b < 50
        config = dict(stage='scaled batch', fold=fold.id, method=method, training_seed=seed,
                      batch_size=b, source_sha256=hashes[c.name], online_weight=5 if method.endswith('w5') else 1,
                      freeze='freeze at 30% of campaign', RF_definition='B3 features and classifier', count_only=True)
        identity = f'{fold.id}__{method}__s{seed}__{R.sha_config(config)[:12]}'
        directory = R.ROOT / 'results/scaled_feedback_runs'; directory.mkdir(parents=True, exist_ok=True)
        path = directory / (identity + '.json')
        if path.exists(): return json.loads(path.read_text(encoding='utf-8'))
        start = time.perf_counter(); base = replace(c, costs=None)
        if method == 'Online-RF':
            base = replace(base, X=A.RF_FEATURES[c.name]); scheduler = A.FeedbackScheduler(c.name, seed, kind='RF')
        else:
            scheduler = A.FeedbackScheduler(c.name, seed, weight=config['online_weight'], initial_scores=A.raw_prior(c, fold, seed))
        campaign = R.campaign(base, fold); commit = R.provenance()
        result = R.replay(campaign, scheduler, seed=seed, config=config, git_commit=commit, b=b)
        row = dict(R.count_metrics(campaign, result.order), fold=fold.id, corpus=c.name, axis=fold.axis, group=fold.group,
                   method=method, seed=seed, batch_size=b, config_hash=result.config_hash,
                   git_commit=commit, wall_seconds=time.perf_counter()-start)
        orderpath = path.with_suffix('.npz')
        np.savez_compressed(orderpath, order=result.order, round_seconds=result.round_seconds, config_json=json.dumps(config, sort_keys=True),
                            target_indices=fold.target, source_indices=fold.source, git_commit=commit, seed=seed)
        row['order_path'] = orderpath.relative_to(R.ROOT).as_posix()
        path.write_text(json.dumps(row, indent=2, default=lambda v: v.item()), encoding='utf-8'); return row


def scaled_run(workers):
    A.initialize(); hashes = A.source_hashes()
    tasks = [(f.id, m, s, hashes) for f in A.FOLDS.values() if batch_size(len(f.target)) < 50 for m in METHODS for s in range(5)]
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=A.initialize) as pool:
        futures = {pool.submit(sensitivity_worker, t): t for t in tasks}
        for n, future in enumerate(as_completed(futures), 1):
            future.result(); print(json.dumps(dict(completed=n, total=len(tasks), elapsed_s=round(time.perf_counter()-start, 1), last=futures[future][:3])), flush=True)


def scaled_report():
    A.initialize(); baseline = pd.read_csv(R.final_path('rq2_deployment','deployment_fold_means.csv'))
    rows = [json.loads(p.read_text(encoding='utf-8')) for p in (R.ROOT / 'results/scaled_feedback_runs').glob('*.json')]
    frame = pd.DataFrame(rows)
    expected = {(f.id, m, s) for f in A.FOLDS.values() if batch_size(len(f.target)) < 50 for m in METHODS for s in range(5)}
    assert set(frame[['fold', 'method', 'seed']].itertuples(index=False, name=None)) == expected and len(frame) == len(expected)
    for row in rows:
        saved = np.load(R.ROOT / row['order_path']); f = A.FOLDS[row['fold']]; config = json.loads(str(saved['config_json']))
        assert R.sha_config(config) == row['config_hash'] and config['batch_size'] == batch_size(len(f.target))
        assert np.array_equal(saved['source_indices'], f.source) and np.array_equal(saved['target_indices'], f.target)
        order = saved['order']; assert np.array_equal(np.sort(order), np.arange(len(f.target)))
        metrics = R.count_metrics(SimpleNamespace(y_T=A.CORPORA[f.corpus].y[f.target]), order)
        for key in PA.METRICS: assert abs(metrics[key]-row[key]) < 1e-12
        assert len(saved['round_seconds']) == int(np.ceil(len(f.target)/row['batch_size']))
    frame.to_csv(R.ROOT / 'results/feedback_scaled_runs.csv', index=False, lineterminator='\n')
    means = frame.groupby(['corpus', 'axis', 'fold', 'method', 'batch_size'])[PA.METRICS].mean().reset_index()
    unchanged = [f.id for f in A.FOLDS.values() if batch_size(len(f.target)) == 50]
    original = baseline[baseline.fold.isin(unchanged) & baseline.method.isin(METHODS)].copy(); original['batch_size'] = 50
    means = pd.concat([means, original], ignore_index=True); assert len(means) == 108 * 3
    means.to_csv(R.final_path('rq4_feedback','feedback_scaled.csv'), index=False, lineterminator='\n')
    report_comparisons(means, baseline, frame, unchanged,
                       pd.read_csv(R.ROOT / 'results/ranking_runs.csv'))
    audit = dict(runs=len(frame), scaled_folds=len(expected)//15, batch50_folds=len(unchanged))
    print(json.dumps(audit), flush=True)


def report_comparisons(means, baseline, frame, unchanged, source_runs):
    recovery_tables(means, baseline, 'feedback_scaled')
    paired = []; small = []
    for (corpus, axis), sub in means.groupby(['corpus', 'axis']):
        for method in METHODS:
            base_method = PA.feedback_baseline(method)
            for metric in PA.METRICS:
                scores = sub[sub.method == method].set_index('fold')[metric]
                offline = baseline[(baseline.method == base_method) & baseline.fold.isin(scores.index)].set_index('fold')[metric].reindex(scores.index)
                diff = scores-offline; med, lo, hi = PA.bootstrap_median(diff)
                if len(scores) >= 5:
                    stat, p = PA.safe_wilcoxon(scores, offline)
                    paired.append(dict(corpus=corpus, axis=axis, method=method, baseline_method=base_method, metric=metric, folds=len(scores), statistic=stat,
                                       p_unadjusted=p, median_difference=med, ci_low=lo, ci_high=hi))
                else:
                    for fold in scores.index: small.append(dict(corpus=corpus, axis=axis, method=method, baseline_method=base_method, metric=metric,
                                                               fold=fold, difference=diff.loc[fold]))
    pd.DataFrame(paired).to_csv(R.final_path('rq4_feedback','feedback_scaled_paired_tests.csv'), index=False, lineterminator='\n')
    pd.DataFrame(small).to_csv(R.ROOT / 'results/feedback_scaled_small_axes.csv', index=False, lineterminator='\n')
    # Intervals across paired training seeds, using existing offline seed rows.
    # Reuse seed rows for folds that keep batch size 50.
    seed_online = pd.concat([frame[frame.axis != 'random'][['fold','method','seed',*PA.METRICS]],
        source_runs[source_runs.fold.isin(unchanged) & (source_runs.axis != 'random') & source_runs.method.isin(METHODS)][['fold','method','seed',*PA.METRICS]]],ignore_index=True)
    assert len(seed_online)==78*3*5
    seed_online['baseline_method'] = seed_online.method.map(PA.feedback_baseline)
    offline = source_runs[source_runs.method.isin(['B1', 'B3'])][['fold', 'seed', 'method', *PA.METRICS]].rename(columns={'method': 'baseline_method'})
    seed_pairs = seed_online.merge(offline, on=['fold', 'seed', 'baseline_method'], suffixes=('_online', '_offline'), validate='many_to_one')
    assert len(seed_pairs) == len(seed_online)
    seed_rows = []
    for (fold, method), sub in seed_pairs.groupby(['fold', 'method']):
        for metric in PA.METRICS:
            diff = sub[metric+'_online']-sub[metric+'_offline']
            seed_rows.append(dict(fold=fold, method=method, baseline_method=PA.feedback_baseline(method), metric=metric, seeds=len(diff),
                                  mean_difference=float(diff.mean()), p025=float(diff.quantile(.025)), p975=float(diff.quantile(.975))))
    pd.DataFrame(seed_rows).to_csv(R.ROOT / 'results/feedback_scaled_seed_intervals.csv', index=False, lineterminator='\n')

def main():
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['scaled', 'scaled-report']); p.add_argument('--workers', type=int, default=8)
    args = p.parse_args(); R.provenance()
    if args.stage == 'scaled': scaled_run(args.workers); scaled_report()
    else: scaled_report()


if __name__ == '__main__': main()
