"""Shared SDC-Prioritizer dataset and scoring routines."""
import csv, sys
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from cost import cost_metrics

from cost import artifact_root



def load_csv(rel):
    with (artifact_root() / rel.replace(chr(92), '/')).open(encoding='utf-8', newline='') as stream:
        rows = [x for x in csv.reader(stream) if x and x[0] != 'direct_distance']
    F = np.array([[float(v) for v in r[:16]] for r in rows], dtype=np.float64)
    c = np.array([float(r[18]) for r in rows], dtype=np.float64)
    y = np.array([1 if r[19].strip().lower() == 'unsafe' else 0 for r in rows], dtype=np.int64)
    keys = [tuple(round(float(v), 3) for v in r[:16]) for r in rows]
    return F, c, y, keys


def crossfit_pred(F, c):
    z = np.log(np.maximum(c, 1e-6))
    oof = np.empty_like(z)
    for tr, te in KFold(5, shuffle=True, random_state=0).split(F):
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, random_state=0)
        oof[te] = m.fit(F[tr], z[tr]).predict(F[te])
    return np.exp(oof)


def upstream_greedy(F, cost):
    """Exact translation of the released runGreedy.m (O(n^2) vectorized)."""
    # MATLAB pdist(Features, "seuclidean") divides by sample std (ddof=1)
    sd = F.std(axis=0, ddof=1)
    sd[sd == 0] = 1.0
    D = squareform(pdist(F / sd, metric='euclidean'))
    n = len(F)
    # Column-major search for the maximum pairwise distance (matching MATLAB find).
    mx = D.max()
    cols, rows = np.nonzero(D.T == mx)
    first = int(rows[0])
    second = int(rows[1]) if len(rows) > 1 and int(rows[1]) != first else int(cols[0])
    assert first != second
    perm = np.empty(n, dtype=int)
    perm[0], perm[1] = first, second
    used = np.zeros(n, dtype=bool)
    used[first] = True; used[second] = True
    dist_sum = D[:, first] + D[:, second]
    c_safe = np.maximum(cost, 1e-9)
    for idx in range(2, n):
        avg = np.where(used, -np.inf, dist_sum / c_safe)
        best = int(np.argmax(avg))  # MATLAB > strictly takes first index on ties, same as argmax
        perm[idx] = best
        used[best] = True
        dist_sum += D[:, best]
    return perm
