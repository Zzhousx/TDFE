import numpy as np, json, sys
from pathlib import Path
from sklearn.metrics import roc_auc_score
from prioritizer import load_csv, crossfit_pred, upstream_greedy, cost_metrics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime import final_path

F1, c1, y1, _ = load_csv('BeamNG_AI/BeamNG_RF_1/BeamNG_RF_1_Complete.csv')
F15s, c15s, y15s, k15s = load_csv('BeamNG_AI/BeamNG_RF_1_5/BeamNG_RF_1_5_selected.csv')
F15c, c15c, y15c, k15c = load_csv('BeamNG_AI/BeamNG_RF_1_5/BeamNG_RF_1_5_Complete.csv')
Fd, cd, yd, kd = load_csv('Driver_AI/DriverAI_Complete.csv')
d_map = {k: i for i, k in enumerate(kd)}
i15s = [i for i, k in enumerate(k15s) if k in d_map]; id_s = [d_map[k15s[i]] for i in i15s]
i15c = [i for i, k in enumerate(k15c) if k in d_map]; id_c = [d_map[k15c[i]] for i in i15c]

suites = [
    ('BeamNG_RF_1 (1178)', F1, y1, c1, {
        'C_same': c1, 'C_pred': crossfit_pred(F1, c1), 'C_road': F1[:, 1], 'C_const': np.ones_like(c1)}),
    ('Shared2156 Target=BeamNG1.5_sel', F15s[i15s], y15s[i15s], c15s[i15s], {
        'C_same(B1.5)': c15s[i15s], 'C_post(DriverAI)': cd[id_s],
        'C_pred': crossfit_pred(F15s[i15s], c15s[i15s]), 'C_road': F15s[i15s, 1], 'C_const': np.ones(len(i15s))}),
    ('Shared2156 Target=DriverAI', F15s[i15s], yd[id_s], cd[id_s], {
        'C_same(DriverAI)': cd[id_s], 'C_hist(B1.5)': c15s[i15s],
        'C_pred': crossfit_pred(F15s[i15s], cd[id_s]), 'C_road': F15s[i15s, 1], 'C_const': np.ones(len(i15s))}),
    ('Shared5625 Target=BeamNG1.5_full', F15c[i15c], y15c[i15c], c15c[i15c], {
        'C_same(B1.5)': c15c[i15c], 'C_post(DriverAI)': cd[id_c],
        'C_pred': crossfit_pred(F15c[i15c], c15c[i15c]), 'C_road': F15c[i15c, 1], 'C_const': np.ones(len(i15c))}),
    ('Shared5625 Target=DriverAI_full', F15c[i15c], yd[id_c], cd[id_c], {
        'C_same(DriverAI)': cd[id_c], 'C_hist(B1.5)': c15c[i15c],
        'C_pred': crossfit_pred(F15c[i15c], cd[id_c]), 'C_road': F15c[i15c, 1], 'C_const': np.ones(len(i15c))}),
]

out = {}
for name, F, y, ce, treats in suites:
    print(f'=== {name} (n={len(y)}, F={int(y.sum())}) ===')
    out[name] = {}
    for tn, cs in treats.items():
        auc = float(roc_auc_score(y, -cs)) if np.ptp(cs) > 0 else 0.5
        mg = cost_metrics(upstream_greedy(F, cs), y, ce)
        mc = cost_metrics(np.argsort(cs, kind='stable'), y, ce)
        out[name][tn] = dict(auc=auc, greedy=mg, cost_only=mc)
        print(f"  {tn:18s} | AUC(-c)={auc:.3f} | Greedy: APFDc={mg['APFDc']:.3f} APFD={mg['APFD']:.3f} R@10={mg['Recall10']:.3f} Cost10={mg['CostTo10thFailure']:.0f}s | 1/c-only: APFDc={mc['APFDc']:.3f} R@10={mc['Recall10']:.3f}")
final_path('rq1_boundary', 'shared_roads_greedy.json').write_text(json.dumps(out, indent=2), encoding='utf-8', newline='\n')
