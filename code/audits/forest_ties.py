"""Random forest score ties."""
import argparse
import sys, csv, math, time
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
from tdfe.data import load_corpora, make_folds  # noqa
from row_ties import expected_nrecall_random_ties  # noqa


def rf_fit(X, y, seed, workers=1):
    rng = np.random.RandomState(seed); passing = np.flatnonzero(y == 0).tolist(); failing = np.flatnonzero(y == 1).tolist()
    m = RandomForestClassifier(n_estimators=100, n_jobs=workers, random_state=seed)
    if not passing or not failing:
        return m.fit(X, y)
    if len(passing) > len(failing):
        failing = rng.choice(failing, len(passing) - len(failing), replace=True).tolist() + failing
    elif len(failing) > len(passing):
        passing = rng.choice(passing, len(failing) - len(passing), replace=True).tolist() + passing
    idx = np.array(passing + failing)
    return m.fit(X[idx], y[idx])


def prob(m, X):
    if len(m.classes_) == 1:
        return np.full(len(X), float(m.classes_[0] == 1))
    return m.predict_proba(X)[:, np.flatnonzero(m.classes_ == 1)[0]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    workers = parser.parse_args().workers
    corpora = load_corpora()
    sd = np.load(ROOT / 'data/prepared/sensodat_road_features.npz')
    assert np.array_equal(sd['row_indices'], np.arange(len(corpora['SD'].y)))
    F = {'SD': sd['X'], 'TR': np.load(ROOT / 'data/prepared/travel.npz')['F18'], 'DS': corpora['DS'].X}
    folds = [f for f in make_folds(corpora) if f.axis != 'random']
    out = ROOT / 'results/rq1_boundary/forest_ties.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with open(out, encoding='utf-8') as existing:
            done = {(r['fold'], int(r['seed'])) for r in csv.DictReader(existing)}
    w = None
    t0 = time.time()
    with open(out, 'a', newline='', encoding='utf-8') as fh:
        for i, f in enumerate(folds):
            c = corpora[f.corpus]; y = c.y[f.target]; X = F[f.corpus]
            for seed in range(5):
                if (f.id, seed) in done:
                    continue
                s = prob(rf_fit(X[f.source], c.y[f.source], seed, workers), X[f.target])
                mine = np.argsort(-s, kind='stable')
                saved = sorted((ROOT / 'results/orders/ranking').glob(f'{f.id}__B3__s{seed}__*.npz'))
                match = None
                if saved:
                    z = np.load(saved[0]); match = bool(np.array_equal(z['order'], mine))
                r = expected_nrecall_random_ties(y, [s])
                if r is None:
                    continue
                row = dict(fold=f.id, corpus=f.corpus, axis=f.axis, method='B3', seed=seed, saved_order_match=match, **r)
                if w is None:
                    w = csv.DictWriter(fh, fieldnames=list(row), lineterminator='\n')
                    if not done:
                        w.writeheader()
                w.writerow(row); fh.flush()
            print(f'{i+1}/{len(folds)} {f.id} {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
