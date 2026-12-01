"""Row order and score ties."""
import sys, json, math, csv
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from tdfe.data import load_corpora, make_folds  # noqa: E402

B = 0.10


def auc_pos(y):
    """AUC of row position predicting failure (0.5 = no information)."""
    pos = np.arange(len(y))
    if y.sum() == 0 or y.sum() == len(y):
        return None
    u = mannwhitneyu(pos[y == 1], pos[y == 0]).statistic
    return float(u / (y.sum() * (len(y) - y.sum())))


def nrecall_of_order(y, order, b=B):
    n, F = len(y), int(y.sum()); k = math.floor(b * n)
    if F == 0 or k == 0:
        return None
    return y[order[:k]].sum() / min(k, F)


def expected_nrecall_random_ties(y, keys, b=B):
    """keys: list of arrays, primary first, larger = earlier (all converted to descending).
    Returns (stable-index nRecall, expected nRecall under uniformly random tie-breaking,
    size of boundary tie group, slots decided by tie-breaking)."""
    n, F = len(y), int(y.sum()); k = math.floor(b * n)
    if F == 0 or k == 0:
        return None
    # composite key -> tie groups
    K = np.column_stack(keys)
    order = np.lexsort(tuple(-K[:, j] for j in reversed(range(K.shape[1]))))  # stable on index
    stable = y[order[:k]].sum() / min(k, F)
    Ks = K[order]
    # group boundaries
    change = np.r_[True, np.any(Ks[1:] != Ks[:-1], axis=1)]
    gid = np.cumsum(change) - 1
    g_at_cut = gid[k - 1]
    in_g = np.flatnonzero(gid == g_at_cut)
    start, end = in_g[0], in_g[-1] + 1
    above = y[order[:start]].sum()
    slots = k - start
    gsize = end - start
    gfail = y[order[start:end]].sum()
    exp_hits = above + slots * gfail / gsize
    tie_decided = slots if gsize > slots else 0
    return dict(stable=float(stable), expected=float(exp_hits / min(k, F)), k=k, F=F,
                cut_group_size=int(gsize), slots_in_cut_group=int(slots), cut_group_failures=int(gfail),
                tie_decided_slots=int(tie_decided),
                distinct_scores=int(gid[-1] + 1), n=n)


def main():
    corpora = load_corpora()
    folds = [f for f in make_folds(corpora) if f.axis != 'random']
    assert len(folds) == 78
    # ---- corpus level
    corp = {}
    for name, c in corpora.items():
        y = c.y
        runs = 1 + int(np.sum(y[1:] != y[:-1]))
        p = y.mean(); n = len(y)
        exp_runs = 1 + 2 * n * p * (1 - p)
        first10 = y[: n // 10].mean()
        corp[name] = dict(n=n, failures=int(y.sum()), rate=float(p), auc_position=auc_pos(y),
                          runs=runs, expected_runs_if_shuffled=float(exp_runs),
                          failure_rate_first_10pct_rows=float(first10),
                          lag1_autocorr=float(np.corrcoef(y[1:], y[:-1])[0, 1]))
    out = ROOT / 'results/rq1_boundary'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'row_order_summary.json').write_text(json.dumps(corp, indent=2), encoding='utf-8', newline='\n')

    # ---- fold level: row order inside each target set
    rows = []
    for f in folds:
        y = corpora[f.corpus].y[f.target]
        n, F = len(y), int(y.sum()); k = math.floor(B * n)
        idx_order = np.arange(n)
        rows.append(dict(fold=f.id, corpus=f.corpus, axis=f.axis, n=n, F=F, k=k,
                         auc_position=auc_pos(y),
                         nrecall_row_order=nrecall_of_order(y, idx_order),
                         nrecall_reverse_row_order=nrecall_of_order(y, idx_order[::-1]),
                         nrecall_random_expect=None if F == 0 or k == 0 else (k * F / n) / min(k, F)))
    with open(out / 'row_order_folds.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)

    # ---- ties: B1 (cached raw GBDT scores, 5 seeds) and B2 (heuristic lexsort keys)
    trows = []
    for f in folds:
        c = corpora[f.corpus]; y = c.y[f.target]; X = c.X[f.target]
        for seed in range(5):
            p = ROOT / 'cache/ranking_scores' / f'{f.id}__s{seed}.npz'
            if not p.exists():
                continue
            z = np.load(p)
            assert np.array_equal(z['target_indices'], f.target)
            r = expected_nrecall_random_ties(y, [z['raw']])
            if r:
                trows.append(dict(fold=f.id, corpus=f.corpus, axis=f.axis, method='B1', seed=seed, **r))
        # B2 heuristic: SD lexsort((X9, -X24)) => primary desc X24, secondary asc X9
        if f.corpus == 'SD':
            keys = [X[:, 24], -X[:, 9]]
        elif f.corpus == 'TR':
            keys = [X[:, 11], -X[:, 1]]
        else:
            keys = [-X[:, 45], -X[:, 26]]
        r = expected_nrecall_random_ties(y, keys)
        # sanity: our composite ordering reproduces ranking.heuristic
        if f.corpus == 'SD': ref = np.lexsort((X[:, 9], -X[:, 24]))
        elif f.corpus == 'TR': ref = np.lexsort((X[:, 1], -X[:, 11]))
        else: ref = np.lexsort((X[:, 26], X[:, 45]))
        Kc = np.column_stack(keys)
        mine = np.lexsort(tuple(-Kc[:, j] for j in reversed(range(Kc.shape[1]))))
        assert np.array_equal(mine, ref), f.id
        if r:
            trows.append(dict(fold=f.id, corpus=f.corpus, axis=f.axis, method='B2', seed=-1, **r))
    with open(out / 'row_ties.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(trows[0]), lineterminator='\n'); w.writeheader(); w.writerows(trows)
    print(json.dumps(corp, indent=1))
    print('fold rows', len(rows), 'tie rows', len(trows))


if __name__ == '__main__':
    main()
