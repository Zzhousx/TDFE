"""Paired repeat and bootstrap summaries for the label exchange experiment."""
import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from runtime import final_path

TARGET_BUDGETS = (1, 2, 5, 10, 20, 40, 80)
SOURCE_BUDGETS = (*TARGET_BUDGETS, 100)
BOOTSTRAPS = 20_000
TOLERANCE = 1e-12


def report(source, labels, directory=None):
    repeats, summaries = [], []
    target = labels[labels.model == 'WITHIN']
    for fold, source_fold in source.groupby('fold'):
        target_fold = target[target.fold == fold]
        seeds = sorted(source_fold.seed.unique())
        if len(seeds) != 10 or seeds != sorted(target_fold.seed.unique()):
            raise ValueError(f'{fold}: expected ten paired source and target repeats')

        def grid(frame, value, column, levels):
            return frame.pivot(index='seed', columns=column, values=value).loc[seeds, list(levels)].to_numpy()

        s = grid(source_fold, 'NormalizedRecall10', 'source_percent', SOURCE_BUDGETS)
        t = grid(target_fold, 'NormalizedRecall10', 'q', TARGET_BUDGETS)
        n = grid(target_fold, 'n_L', 'q', TARGET_BUDGETS)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            draws = np.random.RandomState(0).randint(0, len(seeds), size=(BOOTSTRAPS, len(seeds)))
            bs, bt = np.nanmean(s[draws], axis=1), np.nanmean(t[draws], axis=1)
            source_mean, target_mean = np.nanmean(s, axis=0), np.nanmean(t, axis=0)
        best_source = np.nanmax(s, axis=1)
        full_source = s[:, -1]
        for j, q in enumerate(TARGET_BUDGETS):
            above = t[:, j] > best_source + TOLERANCE
            for i, seed in enumerate(seeds):
                repeats.append(dict(fold=fold, seed=seed, q=q, n_target=n[i,j],
                                    target_recall=t[i,j], full_source_recall=full_source[i],
                                    best_source_recall=best_source[i],
                                    beyond_source_grid=bool(above[i]) if np.isfinite(t[i,j]) else None))
            gain = bt[:,j] - bs[:,-1]
            low, high = np.nanpercentile(gain, [2.5, 97.5]) if np.isfinite(gain).any() else (np.nan, np.nan)
            summaries.append(dict(fold=fold, q=q, target_valid_repeats=int(np.isfinite(t[:,j]).sum()),
                                  target_exceeds_all_source_sizes=int(above.sum()),
                                  target_exceeds_full_source=int((t[:,j] > full_source + TOLERANCE).sum()),
                                  mean_curve_beyond_source_grid=bool(target_mean[j] > np.nanmax(source_mean)),
                                  gain_vs_full_source_pp=100*(target_mean[j] - source_mean[-1]),
                                  bootstrap_low_pp=100*low, bootstrap_high_pp=100*high,
                                  bootstrap_resamples=BOOTSTRAPS, bootstrap_seed=0))
    for filename, data in [('label_exchange_repeats.csv', repeats), ('label_exchange_bootstrap.csv', summaries)]:
        path = directory / filename if directory else final_path('rq3_labels', filename)
        pd.DataFrame(data).to_csv(path, index=False, lineterminator='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, help='Directory containing the two per-repeat input CSVs')
    args = parser.parse_args()
    report(pd.read_csv(args.results / 'source_learning_curve.csv'),
           pd.read_csv(args.results / 'label_budget_runs.csv'), args.results)
