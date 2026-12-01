"""Audit external open-source ADS test selection/prioritization tools under TDFE.

Supports:
1) SDC-Scissor (christianbirchler-org/sdc-scissor, EMSE 2023)
2) Coverage-Guided Road Selection and Prioritization (lakhanqurban/prioritization, SANER 2026)

Paths to upstream checkouts are configured via environment variables
`TDFE_SDC_SCISSOR` and `TDFE_PRIORITIZATION` (or CLI flags). Upstream code is
invoked directly without modifying any repository file.
"""
import argparse
import csv
import json
import logging
import math
import os
import shutil
import sys
import tempfile
import types
import warnings
import zipfile
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler, normalize, scale
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from runtime import final_path  # noqa: E402


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list:
    """Return the 95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return [max(0.0, center - half), min(1.0, center + half)]


def audit_sdc_scissor(repo_dir: Path, k_perm: int = 100, k_large: int = 50) -> dict:
    """Run MR0/MR1 and preprocessing audits on christianbirchler-org/sdc-scissor."""
    sys.path.insert(0, str(repo_dir))
    from sdc_scissor.machine_learning_api.cost_effectiveness_evaluator import (
        CostEffectivenessEvaluator,
    )
    from sdc_scissor.machine_learning_api.model_evaluator import ModelEvaluator

    csv_path = repo_dir / "tests" / "sdc_scissor" / "machine_learning_api" / "test_road_features.csv"
    df_orig = pd.read_csv(csv_path)

    def run_native_ce(df_input, clf_factory, time_col="test_duration", seed=42, top_k=5):
        """Capture ranked unsafe test IDs from native CostEffectivenessEvaluator."""
        captured = {}
        orig_sort_values = pd.DataFrame.sort_values

        def spy_sort_values(self_df, *args, **kwargs):
            res = orig_sort_values(self_df, *args, **kwargs)
            by = kwargs.get("by", args[0] if args else None)
            if by == ["FAIL_prob"]:
                captured["unsafe_order"] = res["test_id"].tolist()
                captured["unsafe_probs"] = [float(x) for x in res["FAIL_prob"].tolist()]
            return res

        pd.DataFrame.sort_values = spy_sort_values
        try:
            np.random.seed(seed)
            ev = CostEffectivenessEvaluator(
                classifier=clf_factory(),
                data_frame=df_input.copy(),
                label="safety",
                time_attribute=time_col,
            )
            ce_val, _ = ev.evaluate_with_random_baseline(train_split=0.8, top_k=top_k)
            captured["ce"] = float(ce_val)
        finally:
            pd.DataFrame.sort_values = orig_sort_values
        return captured

    models = {
        "LogisticRegression": lambda: LogisticRegression(max_iter=10000, random_state=42),
        "GaussianNB": lambda: GaussianNB(),
        "RandomForest": lambda: RandomForestClassifier(random_state=42),
        "GradientBoosting": lambda: GradientBoostingClassifier(random_state=42),
        "DecisionTree": lambda: DecisionTreeClassifier(random_state=42),
    }

    # Identify test-split IDs produced by native random_state=12 split.
    dd_shuf = df_orig.dropna().sample(frac=1, ignore_index=True, random_state=12)
    n_train = int(len(dd_shuf) * 0.8)
    test_ids = set(dd_shuf.iloc[n_train:]["test_id"].tolist())

    rng = np.random.default_rng(202601)
    ce_results = {}
    tot_mr0_v = tot_mr0_n = 0
    tot_dur_v = tot_dur_n = 0
    tot_ext_v = tot_ext_n = 0
    tot_lab_v = tot_lab_n = 0

    for name, factory in models.items():
        base = run_native_ce(df_orig, factory, seed=42, top_k=5)
        base_order = base["unsafe_order"]

        mr0_v = 0
        for _ in range(10):
            if run_native_ce(df_orig, factory, seed=42, top_k=5)["unsafe_order"] != base_order:
                mr0_v += 1

        dur_v = dur_top5_v = 0
        for _ in range(k_perm):
            df_p = df_orig.copy()
            df_p["test_duration"] = rng.permutation(df_p["test_duration"].to_numpy())
            ord_p = run_native_ce(df_p, factory, seed=42, top_k=5)["unsafe_order"]
            if ord_p != base_order:
                dur_v += 1
            if ord_p[:5] != base_order[:5]:
                dur_top5_v += 1

        ext_v = 0
        for _ in range(k_perm):
            df_e = df_orig.copy()
            df_e["post_exec_max_cte"] = rng.uniform(0.0, 5.0, size=len(df_e))
            if run_native_ce(df_e, factory, seed=42, top_k=5)["unsafe_order"] != base_order:
                ext_v += 1

        lab_v = 0
        mask_test = df_orig["test_id"].isin(test_ids)
        for _ in range(k_perm):
            df_l = df_orig.copy()
            df_l.loc[mask_test, "safety"] = rng.permutation(df_l.loc[mask_test, "safety"].to_numpy())
            if run_native_ce(df_l, factory, seed=42, top_k=5)["unsafe_order"] != base_order:
                lab_v += 1

        ce_results[name] = {
            "unsafe_predicted_count": len(base_order),
            "mr0_violations": mr0_v,
            "mr0_trials": 10,
            "mr1_duration_violations": dur_v,
            "mr1_duration_top5_violations": dur_top5_v,
            "mr1_duration_trials": k_perm,
            "mr1_duration_wilson95": wilson_ci(dur_v, k_perm),
            "mr1_extra_col_violations": ext_v,
            "mr1_extra_col_trials": k_perm,
            "mr1_test_label_violations": lab_v,
            "mr1_test_label_trials": k_perm,
        }
        tot_mr0_v += mr0_v
        tot_mr0_n += 10
        tot_dur_v += dur_v
        tot_dur_n += k_perm
        tot_ext_v += ext_v
        tot_ext_n += k_perm
        tot_lab_v += lab_v
        tot_lab_n += k_perm

    # Large-scale check on bundled BeamNG_RF_1_5_Complete.csv (N=5,638).
    large_csv = (
        repo_dir
        / "sdc_scissor"
        / "sdc_prioritizer"
        / "datasets"
        / "fullroad"
        / "BeamNG_AI"
        / "BeamNG_RF_1_5"
        / "BeamNG_RF_1_5_Complete.csv"
    )
    df_large = pd.read_csv(large_csv)
    df_large["mean_road_diversity"] = 0.0
    df_large["full_road_diversity"] = 0.0
    df_large["test_id"] = np.arange(len(df_large))
    df_large["safety"] = df_large["safety"].map({"safe": "PASS", "unsafe": "FAIL"})

    large_results = {}
    for name, factory in [
        ("GaussianNB", lambda: GaussianNB()),
        ("DecisionTree", lambda: DecisionTreeClassifier(random_state=42)),
        ("RandomForest", lambda: RandomForestClassifier(n_estimators=50, random_state=42)),
    ]:
        base_l = run_native_ce(df_large, factory, time_col="duration_seconds", seed=42, top_k=10)["unsafe_order"]
        v_l = 0
        for _ in range(k_large):
            df_lp = df_large.copy()
            df_lp["duration_seconds"] = rng.permutation(df_lp["duration_seconds"].to_numpy())
            if run_native_ce(df_lp, factory, time_col="duration_seconds", seed=42, top_k=10)["unsafe_order"] != base_l:
                v_l += 1
        large_results[name] = {
            "n_rows": int(len(df_large)),
            "unsafe_predicted_count": len(base_l),
            "mr1_duration_violations": v_l,
            "mr1_duration_trials": k_large,
            "mr1_duration_wilson95": wilson_ci(v_l, k_large),
        }

    # Check whole-table dropna() coupling with missing values in a post-execution column.
    dropna_changes = 0
    dropna_top5_changes = 0
    dropna_total = 0
    for s in range(10):
        rng_na = np.random.default_rng(700 + s)
        df_na = df_orig.copy()
        df_na["post_exec_optional_metric"] = np.where(
            rng_na.random(len(df_na)) < 0.15, np.nan, rng_na.uniform(0, 1, len(df_na))
        )
        for name, factory in models.items():
            base_ord = run_native_ce(df_orig, factory, seed=42, top_k=5)["unsafe_order"]
            na_ord = run_native_ce(df_na, factory, seed=42, top_k=5)["unsafe_order"]
            dropna_total += 1
            if na_ord != base_ord:
                dropna_changes += 1
            if na_ord[:5] != base_ord[:5]:
                dropna_top5_changes += 1

    # Check pre-split global standardization (L4) in ModelEvaluator.
    me_features = list(ModelEvaluator(df_orig, "safety").road_features)
    dd_me = df_orig[me_features + ["safety"]].dropna().reset_index(drop=True)
    X_raw = dd_me[me_features].to_numpy()
    y_me = (dd_me["safety"].to_numpy() == "FAIL").astype(int)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    splits = list(skf.split(X_raw, y_me))

    X_global = scale(normalize(X_raw))
    l4_results = {}
    for name, factory in models.items():
        preds_g = np.zeros(len(y_me), dtype=int)
        probs_g = np.zeros(len(y_me), dtype=float)
        preds_c = np.zeros(len(y_me), dtype=int)
        probs_c = np.zeros(len(y_me), dtype=float)
        for tr, te in splits:
            mg = factory()
            mg.fit(X_global[tr], y_me[tr])
            preds_g[te] = mg.predict(X_global[te])
            probs_g[te] = mg.predict_proba(X_global[te])[:, 1]

            X_tr_n = normalize(X_raw[tr])
            X_te_n = normalize(X_raw[te])
            scaler = StandardScaler().fit(X_tr_n)
            mc = factory()
            mc.fit(scaler.transform(X_tr_n), y_me[tr])
            preds_c[te] = mc.predict(scaler.transform(X_te_n))
            probs_c[te] = mc.predict_proba(scaler.transform(X_te_n))[:, 1]

        l4_results[name] = {
            "pred_flips": int(np.sum(preds_g != preds_c)),
            "n_rows": int(len(y_me)),
            "max_abs_prob_diff": float(np.max(np.abs(probs_g - probs_c))),
            "full_order_identical": bool(np.array_equal(np.argsort(-probs_g), np.argsort(-probs_c))),
            "f1_global": float(metrics.f1_score(y_me, preds_g)),
            "f1_fold_clean": float(metrics.f1_score(y_me, preds_c)),
        }

    return {
        "tool": "SDC-Scissor (christianbirchler-org/sdc-scissor, EMSE 2023)",
        "official_test_csv_rows": int(len(df_orig)),
        "official_test_csv_fails": int((df_orig["safety"] == "FAIL").sum()),
        "cost_effectiveness_evaluator": {
            "per_classifier": ce_results,
            "aggregate": {
                "mr0_violations": tot_mr0_v,
                "mr0_trials": tot_mr0_n,
                "mr1_duration_violations": tot_dur_v,
                "mr1_duration_trials": tot_dur_n,
                "mr1_duration_wilson95": wilson_ci(tot_dur_v, tot_dur_n),
                "mr1_extra_col_violations": tot_ext_v,
                "mr1_extra_col_trials": tot_ext_n,
                "mr1_extra_col_wilson95": wilson_ci(tot_ext_v, tot_ext_n),
                "mr1_test_label_violations": tot_lab_v,
                "mr1_test_label_trials": tot_lab_n,
                "mr1_test_label_wilson95": wilson_ci(tot_lab_v, tot_lab_n),
            },
        },
        "large_scale_beamng_rf15": large_results,
        "dropna_missing_post_col_coupling": {
            "source_location": "sdc_scissor/machine_learning_api/cost_effectiveness_evaluator.py:48",
            "missing_rate": 0.15,
            "order_changes": dropna_changes,
            "top5_changes": dropna_top5_changes,
            "trials": dropna_total,
        },
        "model_evaluator_global_scaling_L4": {
            "source_locations": [
                "sdc_scissor/machine_learning_api/model_evaluator.py:87-88",
                "sdc_scissor/machine_learning_api/model_evaluator.py:176-177",
                "sdc_scissor/machine_learning_api/model_evaluator.py:128-146 (grid_search full-data CV)",
            ],
            "per_classifier": l4_results,
        },
    }


def _install_prioritization_shims():
    """Inject pure-geometry helpers for utils.road_utils and 1D DTW without editing upstream files."""
    if "fastdtw" not in sys.modules:
        fastdtw_mod = types.ModuleType("fastdtw")

        def _dtw_1d(x, y, dist=None):
            a = np.asarray(x, dtype=float).reshape(-1)
            b = np.asarray(y, dtype=float).reshape(-1)
            n, m = len(a), len(b)
            cost = np.abs(a[:, None] - b[None, :])
            dp = np.full((n + 1, m + 1), np.inf)
            dp[0, 0] = 0.0
            for i in range(1, n + 1):
                for j in range(1, m + 1):
                    dp[i, j] = cost[i - 1, j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
            return float(dp[n, m]), []

        fastdtw_mod.fastdtw = _dtw_1d
        sys.modules["fastdtw"] = fastdtw_mod

    if "utils.road_utils" not in sys.modules:
        utils_pkg = types.ModuleType("utils")
        road_utils_mod = types.ModuleType("utils.road_utils")

        def calculate_road_length(points):
            if len(points) < 2:
                return 0.0
            pts = np.asarray(points, dtype=float)
            diffs = np.diff(pts[:, :2], axis=0)
            return float(np.sum(np.linalg.norm(diffs, axis=1)))

        def calculate_curvature(points):
            pts = np.asarray(points, dtype=float)
            if len(pts) < 3:
                return np.array([], dtype=float)
            x, y = pts[:, 0], pts[:, 1]
            x1, y1 = x[:-2], y[:-2]
            x2, y2 = x[1:-1], y[1:-1]
            x3, y3 = x[2:], y[2:]
            cross = (x2 - x1) * (y3 - y2) - (y2 - y1) * (x3 - x2)
            d1 = np.hypot(x2 - x1, y2 - y1)
            d2 = np.hypot(x3 - x2, y3 - y2)
            d3 = np.hypot(x3 - x1, y3 - y1)
            denom = d1 * d2 * d3
            return np.where(denom > 1e-12, 2.0 * cross / denom, 0.0)

        road_utils_mod.calculate_curvature = calculate_curvature
        road_utils_mod.calculate_road_length = calculate_road_length
        utils_pkg.road_utils = road_utils_mod
        sys.modules["utils"] = utils_pkg
        sys.modules["utils.road_utils"] = road_utils_mod


def _eval_order_metrics(order_ids, failed_set):
    n = len(order_ids)
    m = sum(1 for r in order_ids if r in failed_set)
    if n == 0 or m == 0:
        return {"apfd": 0.0, "recall_10pct": 0.0, "nrecall_10pct": 0.0, "top10": 0, "top20": 0, "avg_pos": 0.0}
    positions = [i + 1 for i, rid in enumerate(order_ids) if rid in failed_set]
    apfd = 1.0 - (sum(positions) / (n * m)) + (1.0 / (2.0 * n))
    k10 = math.floor(0.10 * n)
    hits10 = sum(1 for rid in order_ids[:k10] if rid in failed_set)
    r10 = hits10 / m
    nr10 = hits10 / min(k10, m) if min(k10, m) > 0 else 0.0
    top10 = sum(1 for rid in order_ids[:10] if rid in failed_set)
    top20 = sum(1 for rid in order_ids[:20] if rid in failed_set)
    return {
        "apfd": float(apfd),
        "recall_10pct": float(r10),
        "nrecall_10pct": float(nr10),
        "top10": int(top10),
        "top20": int(top20),
        "avg_pos": float(np.mean(positions)),
    }


def audit_coverage_prioritization(repo_dir: Path, k_full: int = 100, e2e_seeds=(101, 102, 103, 104, 105), k_dyn_per_seed: int = 20) -> dict:
    """Run MR0/MR1 and ablation audits on lakhanqurban/prioritization (SANER 2026)."""
    logging.disable(logging.WARNING)
    _install_prioritization_shims()
    sys.path.insert(0, str(repo_dir / "Code"))
    from path_config import PathConfig
    from main import RoadAnalyzer

    work_dir = Path(tempfile.mkdtemp(prefix="tdfe_prioritization_audit_"))
    try:
        roads_dir = work_dir / "roads" / "a2"
        dyn_dir = work_dir / "dynamic" / "a2"
        failed_dir = work_dir / "failed"
        (work_dir / "roads").mkdir(parents=True, exist_ok=True)
        (work_dir / "dynamic").mkdir(parents=True, exist_ok=True)
        failed_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(repo_dir / "data" / "roads" / "a2.zip") as z:
            z.extractall(work_dir / "roads")
        with zipfile.ZipFile(repo_dir / "data" / "daynamic_data" / "a2.zip") as z:
            z.extractall(work_dir / "dynamic")
        shutil.copy2(repo_dir / "data" / "failed_roads" / "a2.csv", failed_dir / "a2.csv")

        out_dir = work_dir / "out"
        cfg = PathConfig.create_custom_config(
            base_output_dir=str(out_dir),
            road_data_dir=str(roads_dir),
            dynamic_data_dir=str(dyn_dir),
            failed_roads_dir=str(failed_dir),
        )
        analyzer = RoadAnalyzer(path_config=cfg, use_gpu=False)
        road_files = sorted(roads_dir.glob("*.json"), key=lambda p: int(p.stem))
        analyzer.process_roads_batch(road_files)
        all_roads = list(analyzer.road_metadata.keys())
        true_failed = set(analyzer.failed_road_ids)

        with open(repo_dir / "data" / "prioritization_data" / "a2.json", "r", encoding="utf-8") as f:
            packaged_a2 = json.load(f)
        selected_pkg = [str(r["road_id"]) for r in packaged_a2["prioritized_roads"] if str(r["road_id"]) in analyzer.road_metadata]
        pkg_scores = [r["priority_score"] for r in packaged_a2["prioritized_roads"]]

        # Full SensoDat a2 prioritization audit (N=973).
        res_rel = analyzer.prioritize_selected_roads(selected_pkg, method="hybrid", include_unselected=True)
        ord_rel = [r["road_id"] for r in res_rel]
        m_rel = _eval_order_metrics(ord_rel, true_failed)
        native_apfd = float(analyzer.calculate_apfd(res_rel)["apfd"])

        analyzer_clean = RoadAnalyzer(path_config=cfg, use_gpu=False)
        analyzer_clean.section_registry = analyzer.section_registry
        analyzer_clean.road_metadata = analyzer.road_metadata
        analyzer_clean.failed_road_ids = set()
        res_cln = analyzer_clean.prioritize_selected_roads(selected_pkg, method="hybrid", include_unselected=True)
        ord_cln = [r["road_id"] for r in res_cln]
        m_cln = _eval_order_metrics(ord_cln, true_failed)

        rng = np.random.default_rng(202602)
        r_apfds, r_r10s = [], []
        for _ in range(200):
            perm = rng.permutation(all_roads).tolist()
            mr = _eval_order_metrics(perm, true_failed)
            r_apfds.append(mr["apfd"])
            r_r10s.append(mr["recall_10pct"])

        mr0_v = 0
        for _ in range(10):
            r = analyzer.prioritize_selected_roads(selected_pkg, method="hybrid", include_unselected=True)
            if [x["road_id"] for x in r] != ord_rel:
                mr0_v += 1

        k10 = math.floor(0.10 * len(all_roads))
        base_top10 = set(ord_rel[:k10])
        mr1_lab_full_v = mr1_lab_top10_v = 0
        for _ in range(k_full):
            analyzer.failed_road_ids = set(rng.choice(all_roads, size=len(true_failed), replace=False).tolist())
            r = analyzer.prioritize_selected_roads(selected_pkg, method="hybrid", include_unselected=True)
            op = [x["road_id"] for x in r]
            if op != ord_rel:
                mr1_lab_full_v += 1
            if set(op[:k10]) != base_top10:
                mr1_lab_top10_v += 1
        analyzer.failed_road_ids = true_failed

        base_cln_top10 = set(ord_cln[:k10])
        orig_items = list(analyzer_clean.road_metadata.items())
        row_full_v = row_top10_v = 0
        for _ in range(k_full):
            pidx = rng.permutation(len(orig_items))
            analyzer_clean.road_metadata = {orig_items[i][0]: orig_items[i][1] for i in pidx}
            r = analyzer_clean.prioritize_selected_roads(selected_pkg, method="hybrid", include_unselected=True)
            os_ord = [x["road_id"] for x in r]
            if os_ord != ord_cln:
                row_full_v += 1
            if set(os_ord[:k10]) != base_cln_top10:
                row_top10_v += 1
        analyzer_clean.road_metadata = dict(orig_items)

        # End-to-end 5-seed 60-road audit isolating dynamic telemetry clustering.
        normal_roads = [r for r in all_roads if r not in true_failed]
        seed_records = []
        tot_dyn_sel_v = tot_dyn_ord_v = tot_dyn_top10_v = tot_dyn_trials = 0
        tot_geo_ctrl_v = tot_geo_ctrl_trials = 0

        for seed in e2e_seeds:
            rng_s = np.random.default_rng(seed)
            sub_roads = sorted(
                list(true_failed) + rng_s.choice(normal_roads, size=49, replace=False).tolist(),
                key=int,
            )
            sub_files = [roads_dir / f"{r}.json" for r in sub_roads]
            out_s = work_dir / f"out_s_{seed}"
            cfg_s = PathConfig.create_custom_config(
                base_output_dir=str(out_s),
                road_data_dir=str(roads_dir),
                dynamic_data_dir=str(dyn_dir),
                failed_roads_dir=str(failed_dir),
            )
            an_s = RoadAnalyzer(path_config=cfg_s, use_gpu=False)
            an_s.process_roads_batch(sub_files)
            sec_matches = {}
            for sid, d in an_s.section_registry.items():
                if d.get("type") != "straight":
                    d["matched"] = True
                    sec_matches[sid] = {"matched": True}

            # Cache invariant static-curvature DTW matrix across dynamic permutations.
            dtw_cache = {}
            orig_cpu_dtw = an_s._cpu_dtw_batch

            def _cached_dtw(curv_batch):
                key = (len(curv_batch), tuple(len(c) for c in curv_batch))
                if key not in dtw_cache:
                    dtw_cache[key] = orig_cpu_dtw(curv_batch)
                return dtw_cache[key]

            an_s._cpu_dtw_batch = _cached_dtw

            def run_e2e(enable_dyn, failed_ids_set, dyn_perm_map=None):
                an_s.failed_road_ids = set(failed_ids_set)
                if hasattr(an_s, "_dynamic_data_cache"):
                    delattr(an_s, "_dynamic_data_cache")
                orig_load = an_s.load_dynamic_data
                if dyn_perm_map is not None:
                    an_s.load_dynamic_data = lambda rid: orig_load(dyn_perm_map.get(str(rid), str(rid)))
                try:
                    red = an_s.coverage_based_road_reduction(
                        sec_matches,
                        coverage_threshold=1.0,
                        include_dynamic_analysis=enable_dyn,
                        curvature_similarity_threshold=None,
                        enable_dynamic_clustering=enable_dyn,
                        dynamic_weight=0.5,
                    )
                    prio = an_s.prioritize_selected_roads(red["selected_roads"], method="hybrid", include_unselected=True)
                finally:
                    an_s.load_dynamic_data = orig_load
                return red, prio

            red_full, prio_full = run_e2e(True, true_failed)
            red_dyn, prio_dyn = run_e2e(True, set())
            red_geo, prio_geo = run_e2e(False, set())

            rec = {"seed": int(seed), "n_roads": len(sub_roads), "n_curved_sections": len(sec_matches)}
            for tag, red, prio in [
                ("released_dyn_and_label", red_full, prio_full),
                ("no_label_dyn_only", red_dyn, prio_dyn),
                ("pure_preexec_geometry", red_geo, prio_geo),
            ]:
                oids = [r["road_id"] for r in prio]
                mm = _eval_order_metrics(oids, true_failed)
                mm["selected_count"] = len(red["selected_roads"])
                mm["selected_failed_count"] = len(set(red["selected_roads"]) & true_failed)
                rec[tag] = mm

            base_sel = set(red_dyn["selected_roads"])
            base_ord = [r["road_id"] for r in prio_dyn]
            base_t10 = set(base_ord[:10])
            sel_v = ord_v = t10_v = 0
            for _ in range(k_dyn_per_seed):
                perm_r = rng_s.permutation(sub_roads).tolist()
                pmap = {a: b for a, b in zip(sub_roads, perm_r)}
                rp, pp = run_e2e(True, set(), dyn_perm_map=pmap)
                if set(rp["selected_roads"]) != base_sel:
                    sel_v += 1
                op = [x["road_id"] for x in pp]
                if op != base_ord:
                    ord_v += 1
                if set(op[:10]) != base_t10:
                    t10_v += 1

            base_geo_ord = [r["road_id"] for r in prio_geo]
            g_v = 0
            for _ in range(10):
                perm_r = rng_s.permutation(sub_roads).tolist()
                pmap = {a: b for a, b in zip(sub_roads, perm_r)}
                _, pg = run_e2e(False, set(), dyn_perm_map=pmap)
                if [x["road_id"] for x in pg] != base_geo_ord:
                    g_v += 1

            rec["mr1_dynamic_only"] = {
                "trials": k_dyn_per_seed,
                "selected_set_violations": sel_v,
                "full_order_violations": ord_v,
                "top10_violations": t10_v,
            }
            rec["mr1_pure_geometry_control"] = {"trials": 10, "full_order_violations": g_v}
            seed_records.append(rec)

            tot_dyn_sel_v += sel_v
            tot_dyn_ord_v += ord_v
            tot_dyn_top10_v += t10_v
            tot_dyn_trials += k_dyn_per_seed
            tot_geo_ctrl_v += g_v
            tot_geo_ctrl_trials += 10

        e2e_summary = {}
        for tag in ["released_dyn_and_label", "no_label_dyn_only", "pure_preexec_geometry"]:
            e2e_summary[tag] = {}
            for k in ["apfd", "recall_10pct", "nrecall_10pct", "top10", "selected_count", "selected_failed_count"]:
                vals = [r[tag][k] for r in seed_records]
                e2e_summary[tag][f"{k}_mean"] = float(np.mean(vals))
                e2e_summary[tag][f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

        return {
            "tool": "Coverage-Guided Road Selection and Prioritization (lakhanqurban/prioritization, SANER 2026)",
            "dependency_note": "Upstream repo omits utils/road_utils.py; standard 3-point discrete curvature and polyline length are injected externally without modifying upstream files.",
            "source_locations": {
                "same_campaign_failed_csv_loading": "Code/io_operations.py:31-32",
                "greedy_selection_failed_bonus": "Code/coverage_reduction.py:364-370",
                "prioritization_failed_bonus": "Code/prioritization.py:80-84",
                "same_label_evaluation": "Code/comparison_analysis.py:111,164,208,212",
                "dynamic_telemetry_clustering": "Code/clustering.py:188,228,303",
                "score_rounding_ties": "Code/prioritization.py:96",
            },
            "full_a2_prioritization_audit": {
                "n_roads": len(all_roads),
                "n_failed": len(true_failed),
                "packaged_selected_roads": len(selected_pkg),
                "packaged_unique_scores": len(set(pkg_scores)),
                "released_hybrid": m_rel,
                "released_hybrid_native_apfd": native_apfd,
                "de_leaked_hybrid_no_failed_bonus": m_cln,
                "uniform_random_200_mean": {"apfd": float(np.mean(r_apfds)), "recall_10pct": float(np.mean(r_r10s))},
                "apfd_drop_pp": float((m_rel["apfd"] - m_cln["apfd"]) * 100.0),
                "recall10_drop_pp": float((m_rel["recall_10pct"] - m_cln["recall_10pct"]) * 100.0),
                "mr0_violations": mr0_v,
                "mr0_trials": 10,
                "mr1_failed_label_full_order_violations": mr1_lab_full_v,
                "mr1_failed_label_top10pct_violations": mr1_lab_top10_v,
                "mr1_failed_label_trials": k_full,
                "mr1_failed_label_wilson95": wilson_ci(mr1_lab_full_v, k_full),
                "row_order_sensitivity_de_leaked": {
                    "trials": k_full,
                    "full_order_changes": row_full_v,
                    "top10pct_changes": row_top10_v,
                },
            },
            "e2e_5seed_60roads_audit": {
                "seeds": list(e2e_seeds),
                "summary": e2e_summary,
                "mr1_dynamic_only_aggregate": {
                    "trials": tot_dyn_trials,
                    "selected_set_violations": tot_dyn_sel_v,
                    "full_order_violations": tot_dyn_ord_v,
                    "top10_violations": tot_dyn_top10_v,
                    "wilson95": wilson_ci(tot_dyn_ord_v, tot_dyn_trials),
                },
                "mr1_pure_geometry_control_aggregate": {
                    "trials": tot_geo_ctrl_trials,
                    "full_order_violations": tot_geo_ctrl_v,
                    "wilson95": wilson_ci(tot_geo_ctrl_v, tot_geo_ctrl_trials),
                },
                "per_seed": seed_records,
            },
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def write_summary_csv(res: dict, out_csv: Path):
    """Write structured CSV summary aligned with Table 7."""
    rows = []
    if "sdc_scissor" in res:
        sc = res["sdc_scissor"]["cost_effectiveness_evaluator"]["aggregate"]
        mr0_pass = sc["mr0_trials"] - sc["mr0_violations"]
        mr0_str = f"pass ({mr0_pass}/{sc['mr0_trials']})"
        for ch, v_key, t_key, ci_key in [
            ("MR1 post-exec duration", "mr1_duration_violations", "mr1_duration_trials", "mr1_duration_wilson95"),
            ("MR1 extra telemetry col", "mr1_extra_col_violations", "mr1_extra_col_trials", "mr1_extra_col_wilson95"),
            ("MR1 test-set safety label", "mr1_test_label_violations", "mr1_test_label_trials", "mr1_test_label_wilson95"),
        ]:
            rows.append({
                "tool": "SDC-Scissor (EMSE 2023)",
                "component": "CostEffectivenessEvaluator (5 classifiers, N=201)",
                "channel": ch,
                "mr0": mr0_str,
                "violations": sc[v_key],
                "trials": sc[t_key],
                "rate": sc[v_key] / sc[t_key],
                "wilson_lo": sc[ci_key][0],
                "wilson_hi": sc[ci_key][1],
            })
    if "coverage_prioritization" in res:
        cp_full = res["coverage_prioritization"]["full_a2_prioritization_audit"]
        cp_dyn = res["coverage_prioritization"]["e2e_5seed_60roads_audit"]["mr1_dynamic_only_aggregate"]
        cp_geo = res["coverage_prioritization"]["e2e_5seed_60roads_audit"]["mr1_pure_geometry_control_aggregate"]
        full_mr0_pass = cp_full["mr0_trials"] - cp_full["mr0_violations"]
        geo_mr0_pass = cp_geo["trials"] - cp_geo["full_order_violations"]
        rows.append({
            "tool": "Coverage-Guided Prioritization (SANER 2026)",
            "component": "RoadAnalyzer.prioritize_selected_roads (SensoDat a2, N=973)",
            "channel": "MR1 same-run failed_road_ids",
            "mr0": f"pass ({full_mr0_pass}/{cp_full['mr0_trials']})",
            "violations": cp_full["mr1_failed_label_full_order_violations"],
            "trials": cp_full["mr1_failed_label_trials"],
            "rate": cp_full["mr1_failed_label_full_order_violations"] / cp_full["mr1_failed_label_trials"],
            "wilson_lo": cp_full["mr1_failed_label_wilson95"][0],
            "wilson_hi": cp_full["mr1_failed_label_wilson95"][1],
        })
        rows.append({
            "tool": "Coverage-Guided Prioritization (SANER 2026)",
            "component": "End-to-end clustering+reduction+ranking (5x60 roads, label blocked)",
            "channel": "MR1 same-run dynamic telemetry CSV",
            "mr0": f"pass ({geo_mr0_pass}/{cp_geo['trials']}, control)",
            "violations": cp_dyn["full_order_violations"],
            "trials": cp_dyn["trials"],
            "rate": cp_dyn["full_order_violations"] / cp_dyn["trials"],
            "wilson_lo": cp_dyn["wilson95"][0],
            "wilson_hi": cp_dyn["wilson95"][1],
        })
        rows.append({
            "tool": "Coverage-Guided Prioritization (SANER 2026)",
            "component": "End-to-end pure pre-execution geometry (control)",
            "channel": "MR1 same-run dynamic telemetry CSV",
            "mr0": f"pass ({geo_mr0_pass}/{cp_geo['trials']}, control)",
            "violations": cp_geo["full_order_violations"],
            "trials": cp_geo["trials"],
            "rate": cp_geo["full_order_violations"] / cp_geo["trials"],
            "wilson_lo": cp_geo["wilson95"][0],
            "wilson_hi": cp_geo["wilson95"][1],
        })
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["tool", "component", "channel", "mr0", "violations", "trials", "rate", "wilson_lo", "wilson_hi"],
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdc-scissor", type=Path, default=Path(os.environ["TDFE_SDC_SCISSOR"]) if os.environ.get("TDFE_SDC_SCISSOR") else None)
    parser.add_argument("--prioritization", type=Path, default=Path(os.environ["TDFE_PRIORITIZATION"]) if os.environ.get("TDFE_PRIORITIZATION") else None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args()

    if not args.sdc_scissor and not args.prioritization:
        parser.error("Provide at least one of --sdc-scissor (or TDFE_SDC_SCISSOR) / --prioritization (or TDFE_PRIORITIZATION).")

    out = {}
    if args.sdc_scissor:
        out["sdc_scissor"] = audit_sdc_scissor(args.sdc_scissor.resolve())
    if args.prioritization:
        out["coverage_prioritization"] = audit_coverage_prioritization(args.prioritization.resolve())

    json_path = args.out_json or final_path("rq1_boundary", "external_tools_audit.json")
    csv_path = args.out_csv or final_path("rq1_boundary", "external_tools_summary.csv")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
    write_summary_csv(out, csv_path)


if __name__ == "__main__":
    main()
