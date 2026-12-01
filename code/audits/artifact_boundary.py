"""Upstream artifact and row-order boundary checks."""
import json, math
from pathlib import Path
import numpy as np
from prioritizer import load_csv, crossfit_pred, upstream_greedy
import sys
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from tdfe.data import load_corpora, make_folds  # noqa
from ranking import mmr, heuristic  # noqa
from runtime import final_path  # noqa


def filter_py_select(rows_complete, labels):
    """Exact logic of upstream datasets/fullroad/BeamNG_AI/BeamNG_RF_1_5/filter.py
    returning selected row indices."""
    selected = []
    remove = False
    for idx, lab in enumerate(labels):
        if lab == 0:  # "safe"
            selected.append(idx)
        else:
            if not remove:
                selected.append(idx)
            remove = not remove
    return np.array(selected, dtype=int)


def main():
    F1, c1, y1, _ = load_csv('BeamNG_AI/BeamNG_RF_1/BeamNG_RF_1_Complete.csv')
    F15s, c15s, y15s, k15s = load_csv('BeamNG_AI/BeamNG_RF_1_5/BeamNG_RF_1_5_selected.csv')
    F15c, c15c, y15c, k15c = load_csv('BeamNG_AI/BeamNG_RF_1_5/BeamNG_RF_1_5_Complete.csv')
    Fd, cd, yd, kd = load_csv('Driver_AI/DriverAI_Complete.csv')
    d_map = {k: i for i, k in enumerate(kd)}
    i15s = [i for i, k in enumerate(k15s) if k in d_map]; id_s = [d_map[k15s[i]] for i in i15s]

    # 1. MR1 on upstream Greedy across the 3 official benchmarks (20 permutations each, matching GA K=20)
    K = 20
    mr1_greedy = {}
    for bname, F, c_same, c_hist in [
        ('BeamNG_RF_1 (1178)', F1, c1, None),
        ('BeamNG_RF_1_5_selected (2156 shared)', F15s[i15s], c15s[i15s], cd[id_s]),
        ('DriverAI_Complete (2156 shared)', F15s[i15s], cd[id_s], c15s[i15s]),
    ]:
        c_pred = crossfit_pred(F, c_same)
        treats = {'C_same': c_same, 'C_pred': c_pred, 'C_road': F[:, 1], 'C_const': np.ones_like(c_same)}
        if c_hist is not None:
            treats['C_post' if bname.startswith('BeamNG_RF_1_5') else 'C_hist'] = c_hist
        mr1_greedy[bname] = {}
        for tname, c_vec in treats.items():
            ref = upstream_greedy(F, c_vec)
            # MR0 check
            assert np.array_equal(ref, upstream_greedy(F, c_vec))
            v_full = 0; v_top10 = 0
            k10 = math.floor(0.10 * len(F))
            ref_top10 = set(ref[:k10].tolist())
            for pseed in range(K):
                perm = np.random.default_rng(10000 + pseed).permutation(len(F))
                # Permuting target-run post-execution duration c_same:
                c_perm = c_same[perm] if tname == 'C_same' else c_vec
                ord_p = upstream_greedy(F, c_perm)
                if not np.array_equal(ord_p, ref):
                    v_full += 1
                if set(ord_p[:k10].tolist()) != ref_top10:
                    v_top10 += 1
            mr1_greedy[bname][tname] = dict(trials=K, full_order_violations=v_full, top10_set_violations=v_top10)

    # 2. MR1 on upstream filter.py (BeamNG_RF_1_5_Complete -> selected)
    ref_sel = filter_py_select(F15c, y15c)
    v_filter = 0
    for pseed in range(100):
        perm = np.random.default_rng(20000 + pseed).permutation(len(y15c))
        sel_p = filter_py_select(F15c, y15c[perm])
        if not np.array_equal(sel_p, ref_sel):
            v_filter += 1

    # 3. row-order check (Row-order / presentation-order invariance) on 11 target folds (K=20 row permutations)
    corpora = load_corpora()
    folds = {f.id: f for f in make_folds(corpora) if f.axis != 'random'}
    target_folds = ['TR-generator-AdaFrenetic', 'TR-generator-Frenetic', 'TR-generator-Deeper', 'TR-generator-Swat',
                    'DS-road-1', 'DS-road-2', 'DS-road-3', 'DS-road-4',
                    'SD-generator-ambiegen', 'SD-generator-frenetic', 'SD-generator-freneticV']
    row_order = {m: dict(trials=0, full_order_changes=0, top10_set_changes=0, nrecall10_diffs=[]) for m in ['B1', 'B2', 'B5']}

    for fid in target_folds:
        f = folds[fid]; c = corpora[f.corpus]; Xt = c.X[f.target]; yt = c.y[f.target]
        n = len(yt); k10 = math.floor(0.10 * n); F_cnt = int(yt.sum())
        # B1 seed 0 cached raw scores
        raw = np.load(ROOT / 'cache/ranking_scores' / f'{fid}__s0.npz')['raw']
        # Z for B5
        Xs = c.X[f.source]; sd = Xs.std(axis=0); keep = sd > 1e-8
        Z = (Xt[:, keep] - Xs[:, keep].mean(axis=0)) / sd[keep]

        ref_b1 = np.argsort(-raw, kind='stable')
        ref_b2 = heuristic(c, f)
        ref_b5 = mmr(raw, Z)

        for pseed in range(20):
            pi = np.random.default_rng(30000 + pseed).permutation(n)
            # B1 under row permutation pi:
            b1_p = pi[np.argsort(-raw[pi], kind='stable')]
            # B2 under row permutation pi:
            Xp = Xt[pi]
            if f.corpus == 'SD': b2_p = pi[np.lexsort((Xp[:, 9], -Xp[:, 24]))]
            elif f.corpus == 'TR': b2_p = pi[np.lexsort((Xp[:, 1], -Xp[:, 11]))]
            else: b2_p = pi[np.lexsort((Xp[:, 26], Xp[:, 45]))]
            # B5 under row permutation pi:
            b5_p = pi[mmr(raw[pi], Z[pi])]

            for m, ref_o, new_o in [('B1', ref_b1, b1_p), ('B2', ref_b2, b2_p), ('B5', ref_b5, b5_p)]:
                row_order[m]['trials'] += 1
                if not np.array_equal(ref_o, new_o):
                    row_order[m]['full_order_changes'] += 1
                if set(ref_o[:k10].tolist()) != set(new_o[:k10].tolist()):
                    row_order[m]['top10_set_changes'] += 1
                nr_ref = yt[ref_o[:k10]].sum() / min(k10, F_cnt)
                nr_new = yt[new_o[:k10]].sum() / min(k10, F_cnt)
                row_order[m]['nrecall10_diffs'].append(float(nr_new - nr_ref))

    for m in row_order:
        d = row_order[m].pop('nrecall10_diffs')
        row_order[m]['mean_abs_nrecall10_diff_pp'] = float(100 * np.mean(np.abs(d)))
        row_order[m]['max_abs_nrecall10_diff_pp'] = float(100 * np.max(np.abs(d)))

    res = dict(mr1_upstream_greedy=mr1_greedy,
               mr1_upstream_filter_py=dict(trials=100, violations=v_filter, complete_rows=len(y15c), filtered_rows=len(ref_sel), released_selected_rows=len(y15s)),
               row_order_invariance_11folds=row_order)
    print(json.dumps(res, indent=2))
    final_path('rq1_boundary', 'row_order_and_artifact_boundary.json').write_text(json.dumps(res, indent=2), encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
