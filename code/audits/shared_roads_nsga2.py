"""Parallel 10-seed, 1000-gen NSGA-II experiment on the upstream SDC-Prioritizer
Shared2156 roads (BeamNG_RF_1_5_selected <-> DriverAI_Complete), using the
NSGA-II budget (POP=100, GENS=1000).
"""
import argparse
import json, time, random, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from cost import cost_metrics, TPProblem, PMX, hybrid_mutation, POP  # noqa
from runtime import final_path  # noqa
from tdfe.cost_ops import PermutationDuplicateElimination, ExactOrderedNonDominatedSorting  # noqa
from pymoo.algorithms.moo.nsga2 import NSGA2, RankAndCrowdingSurvival  # noqa
from pymoo.factory import get_sampling  # noqa
from pymoo.optimize import minimize  # noqa

from prioritizer import load_csv, crossfit_pred
GENS = 1000
SEEDS = list(range(10))


def _worker(args):
    suite_name, tname, seed, D, cost, y, c_eval = args
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        random.seed(seed); np.random.seed(seed)
        algo = NSGA2(pop_size=POP, sampling=get_sampling('perm_random'), crossover=PMX(), mutation=hybrid_mutation(),
                     eliminate_duplicates=PermutationDuplicateElimination(),
                     survival=RankAndCrowdingSurvival(nds=ExactOrderedNonDominatedSorting()))
        res = minimize(TPProblem(D, cost), algo, ('n_gen', GENS), seed=seed, save_history=False, verbose=False)
        norm = MinMaxScaler().fit_transform(res.F)
        knee = int(np.argmin(np.sqrt(np.sum(norm ** 2, axis=1))))
        order = res.X[knee].astype(int)
        return suite_name, tname, seed, cost_metrics(order, y, c_eval)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    workers = parser.parse_args().workers
    t0 = time.time()
    F15s, c15s, y15s, k15s = load_csv('BeamNG_AI/BeamNG_RF_1_5/BeamNG_RF_1_5_selected.csv')
    Fd, cd, yd, kd = load_csv('Driver_AI/DriverAI_Complete.csv')
    d_map = {k: i for i, k in enumerate(kd)}
    idx_15s = [i for i, k in enumerate(k15s) if k in d_map]
    idx_drv = [d_map[k15s[i]] for i in idx_15s]
    assert len(idx_15s) == 2156

    F_shared = F15s[idx_15s]
    c_b15 = c15s[idx_15s]; y_b15 = y15s[idx_15s]
    c_drv = cd[idx_drv];   y_drv = yd[idx_drv]

    Z = PCA().fit_transform(MinMaxScaler().fit_transform(F_shared))
    D = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)).astype(np.float32)

    suites = {
        'Shared2156_Target_BeamNG15': (y_b15, c_b15, {
            'C_same': c_b15,
            'C_post': c_drv,
            'C_pred': crossfit_pred(F_shared, c_b15),
            'C_const': np.ones_like(c_b15),
        }),
        'Shared2156_Target_DriverAI': (y_drv, c_drv, {
            'C_same': c_drv,
            'C_hist': c_b15,
            'C_pred': crossfit_pred(F_shared, c_drv),
            'C_const': np.ones_like(c_drv),
        }),
    }

    tasks = []
    for sname, (y, ce, treats) in suites.items():
        for tname, c_sched in treats.items():
            for s in SEEDS:
                tasks.append((sname, tname, s, D, c_sched, y, ce))

    rows = {s: {t: {} for t in suites[s][2]} for s in suites}
    print(f'Launching {len(tasks)} GA runs (gens={GENS}, seeds={len(SEEDS)}) across {workers} workers...', flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker, task) for task in tasks]
        done = 0
        for fut in as_completed(futs):
            sname, tname, s, met = fut.result()
            rows[sname][tname][s] = met
            done += 1
            if done % 16 == 0 or done == len(tasks):
                print(f'  {done}/{len(tasks)} done ({time.time()-t0:.1f}s)', flush=True)

    summary = {}
    for sname in suites:
        summary[sname] = {}
        for tname in suites[sname][2]:
            vals = [rows[sname][tname][s] for s in SEEDS]
            summary[sname][tname] = {
                k: float(np.mean([v[k] for v in vals if v[k] is not None]))
                for k in ['APFDc', 'TimeRecall10', 'CostTo10thFailure', 'Recall10', 'APFD']
            }
        replacement = 'C_post' if 'C_post' in suites[sname][2] else 'C_hist'
        a = [rows[sname]['C_same'][s]['APFDc'] for s in SEEDS]
        b = [rows[sname][replacement][s]['APFDc'] for s in SEEDS]
        diff = np.array(a) - np.array(b)
        p_w = float(wilcoxon(a, b, method='exact').pvalue)
        summary[sname][f'C_same_minus_{replacement}_APFDc_pp'] = float(100 * diff.mean())
        summary[sname][f'C_same_vs_{replacement}_wilcoxon_p'] = p_w
        print(f"=== {sname} (gens={GENS}, 10 seeds) ===")
        for tname, m in summary[sname].items():
            if isinstance(m, dict):
                print(f"  {tname:8s} | APFDc={m['APFDc']:.3f} R@10={m['Recall10']:.3f} Cost10={m['CostTo10thFailure']:.0f}s")
        print(f"  C_same - {replacement} = {100*diff.mean():+.2f} pp (exact Wilcoxon p={p_w:.4g})")

    final_path('rq1_boundary', 'shared_roads_nsga2.json').write_text(json.dumps(summary, indent=2), encoding='utf-8', newline='\n')
    print(f'Completed in {time.time()-t0:.1f}s')


if __name__ == '__main__':
    main()
