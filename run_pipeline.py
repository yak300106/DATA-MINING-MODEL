"""
Space-Weather-Driven Drag Anomalies - complete pipeline.

    python run_pipeline.py              # uses cached extracted data if present
    python run_pipeline.py --extract    # re-stream the raw TLE zips (~1-2 min)
    python run_pipeline.py --features   # rebuild features from cached TLE sample
    python run_pipeline.py --quick      # skip EDA, ablation and permutation importance

Steps
  1. Extract LEO TLE sample from tle2023/2024/2025.txt.zip
  2. Space-weather indices (NASA OMNI2: Kp, ap, Dst, F10.7)
  3. Preprocessing + feature engineering + labels
  4. EDA
  5. Train 5 methods (DT, K-NN, NB, SVM + proposed SCC) on a chronological split,
     evaluate with 5+ metrics, storm case study, ablation, feature importance.
"""
import argparse
import sys
import time
import warnings

import numpy as np
import pandas as pd

import config as C
from src import extract_tles, space_weather, features, eda, evaluate as E
from src.models import (build_models, build_proposed, CusumRule,
                        BASE_FEATURES, PROPOSED_FEATURES, NOVEL_FEATURES)

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)


def banner(msg):
    print("\n" + "=" * 78 + f"\n{msg}\n" + "=" * 78, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true", help="re-extract from raw zips")
    ap.add_argument("--features", action="store_true", help="rebuild features")
    ap.add_argument("--quick", action="store_true", help="skip EDA/ablation/importance")
    args = ap.parse_args()
    T0 = time.time()

    # ------------------------------------------------------------ 1. extract
    banner("STEP 1  TLE extraction")
    if args.extract or not C.TLE_SAMPLE_FILE.exists():
        extract_tles.main()
        args.features = True
    else:
        print(f"  using cached {C.TLE_SAMPLE_FILE.relative_to(C.ROOT)} "
              "(run with --extract to rebuild)")

    # ------------------------------------------------------- 2. space weather
    banner("STEP 2  Space-weather indices (NASA OMNI2)")
    sw = space_weather.build_daily()
    print(f"  {len(sw)} days | Kp max {sw['kp_max'].max():.1f} | "
          f"Dst min {sw['dst_min'].min():.0f} nT | F10.7 range "
          f"{sw['f107'].min():.0f}-{sw['f107'].max():.0f} sfu")

    # ------------------------------------------------------------ 3. features
    banner("STEP 3  Preprocessing & feature engineering")
    d = features.build(force=args.features)
    lab = d["drag_anomaly"].dropna()
    print(f"  {len(d):,} object-days | {d['norad'].nunique():,} objects | "
          f"anomaly rate {lab.mean():.2%} | maneuver days {int(d['maneuver'].sum()):,}")

    # ----------------------------------------------------------------- 4. EDA
    if not args.quick:
        banner("STEP 4  Exploratory data analysis")
        tle = pd.read_pickle(C.TLE_SAMPLE_FILE)
        tle = tle[tle["norad"].isin(d["norad"].unique())]
        summary = eda.run(tle, d, sw)
        for k, v in summary.items():
            print(f"  {k:<26} {v:,.2f}" if isinstance(v, float) else f"  {k:<26} {v:,}")
        del tle

    # -------------------------------------------------------- 5. modelling
    banner("STEP 5  Modelling - chronological split")
    m = d[d["target"].notna()].copy()
    m["target"] = m["target"].astype(int)
    train = m[m["day"] <= C.TRAIN_END]
    val = m[(m["day"] > C.TRAIN_END) & (m["day"] <= C.VAL_END)]
    test = m[m["day"] > C.VAL_END]
    for nm, part in (("train", train), ("val", val), ("test", test)):
        print(f"  {nm:<5} {part['day'].min().date()} -> {part['day'].max().date()}  "
              f"rows {len(part):>8,}  positives {part['target'].mean():.2%}")
    print(f"\n  Baseline features ({len(BASE_FEATURES)}): {', '.join(BASE_FEATURES)}")
    print(f"  Proposed adds ({len(NOVEL_FEATURES)}): {', '.join(NOVEL_FEATURES)}")

    models = build_models("base") + [build_proposed()]
    rows, curves, cms, preds = {}, {}, {}, {}
    y_test = test["target"].to_numpy()
    for mdl in models + [CusumRule()]:
        t = time.time()
        mdl.fit(train)
        mdl.tune_threshold(val) if not isinstance(mdl, CusumRule) else None
        s = mdl.score(test)
        p = (s >= mdl.threshold).astype(int)
        r = E.metrics(y_test, p, s)
        r.update(E.storm_and_quiet(test, p))
        lt = E.lead_time(test, p)
        r["Storm events detected"] = lt["detected"].mean() if len(lt) else np.nan
        r["Median lead (days)"] = lt["lead_days"].median() if len(lt) else np.nan
        r["Train time (s)"] = mdl.fit_seconds
        rows[mdl.name] = r
        curves[mdl.name] = (y_test, s)
        cms[mdl.name] = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]])
        preds[mdl.name] = p
        print(f"  {mdl.name:<28} F1={r['F1']:.3f}  AUC={r['ROC-AUC']:.3f}  "
              f"P={r['Precision']:.3f}  R={r['Recall']:.3f}  ({time.time() - t:.0f}s)", flush=True)

    pd.to_pickle({"y": y_test, "scores": {k: v[1] for k, v in curves.items()},
                  "thresholds": {mm.name: mm.threshold for mm in models}},
                 C.PROCESSED_DIR / "test_scores.pkl")
    res = pd.DataFrame(rows).T
    main_cols = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC",
                 "FAR (FPR)", "MCC", "PR-AUC", "Storm recall", "Quiet-day FAR",
                 "Storm events detected", "Median lead (days)"]
    res[main_cols + ["TP", "FP", "FN", "TN", "Train time (s)"]].to_csv(
        C.TABLE_DIR / "results_main.csv", float_format="%.4f")

    banner("RESULTS  (test set: May 2024 - Dec 2025)")
    print(res[main_cols[:8]].astype(float).round(3).to_string())
    print()
    print(res[main_cols[8:]].astype(float).round(3).to_string())

    five = [mm.name for mm in models]
    E.plot_metric_bars(res.loc[five].astype(float), "results_1_metrics.png")
    E.plot_curves({k: curves[k] for k in five}, "results_2_roc_pr.png")
    E.plot_confusions({k: cms[k] for k in five}, "results_3_confusion.png")

    # ---- storm case study (Gannon) using the proposed model
    prop = models[-1]
    d_case = d.copy()
    d_case["scc_score"] = prop.score(d_case)
    d_case["scc_alarm"] = (d_case["scc_score"] >= prop.threshold).astype(int)
    E.plot_storm_case(d_case, "scc_score", "scc_alarm", sw, "results_4_gannon_case.png")
    E.plot_storm_case(d_case, "scc_score", "scc_alarm", sw, "results_5_oct2024_case.png",
                      window=("2024-10-01", "2024-10-25"), title="October 2024 storm")
    d_case[["norad", "day", "alt", "da_dt", "z_decay", "cusum", "shell_coh", "kp_max",
            "dst_min", "maneuver", "drag_anomaly", "scc_score", "scc_alarm"]].to_pickle(
        C.PROCESSED_DIR / "scc_scores.pkl")

    if not args.quick:
        # ---- ablation: which evidence component matters?
        banner("ABLATION  (proposed SCC detector)")
        groups = {
            "SCC (all features)": PROPOSED_FEATURES,
            "  - without CUSUM": [f for f in PROPOSED_FEATURES if f != "cusum"],
            "  - without shell/global coherence": [f for f in PROPOSED_FEATURES
                                                   if f not in ("shell_coh", "global_coh")],
            "  - without quiet-time baseline (z, base)": [
                f for f in PROPOSED_FEATURES
                if f not in ("z_decay", "z_decay_lag1", "z_decay_3d", "base_med", "cusum")],
            "  - without space weather": [f for f in PROPOSED_FEATURES if f not in (
                "kp_max", "dst_min", "ap_mean", "f107", "kp_max_lag1", "d_dst",
                "ap_3day", "f107_81")],
            "GBDT on baseline features only": BASE_FEATURES,
        }
        ab = {}
        for name, feats in groups.items():
            mdl = build_proposed(feats, name).fit(train)
            mdl.tune_threshold(val)
            s = mdl.score(test)
            p = (s >= mdl.threshold).astype(int)
            r = E.metrics(y_test, p, s)
            ab[name] = {k: r[k] for k in ("Precision", "Recall", "F1", "ROC-AUC", "PR-AUC")}
            print(f"  {name:<44} F1={r['F1']:.3f}  AUC={r['ROC-AUC']:.3f}  PR-AUC={r['PR-AUC']:.3f}")
        # baselines given the proposed evidence features
        for mdl in build_models("full"):
            mdl.fit(train)
            mdl.tune_threshold(val)
            s = mdl.score(test)
            p = (s >= mdl.threshold).astype(int)
            r = E.metrics(y_test, p, s)
            ab[mdl.name] = {k: r[k] for k in ("Precision", "Recall", "F1", "ROC-AUC", "PR-AUC")}
            print(f"  {mdl.name:<44} F1={r['F1']:.3f}  AUC={r['ROC-AUC']:.3f}  PR-AUC={r['PR-AUC']:.3f}")
        pd.DataFrame(ab).T.to_csv(C.TABLE_DIR / "results_ablation.csv", float_format="%.4f")

        # ---- permutation importance of the proposed model
        banner("FEATURE IMPORTANCE  (permutation, proposed SCC)")
        from sklearn.metrics import roc_auc_score
        rng = np.random.default_rng(C.RANDOM_STATE)
        samp = test.sample(min(60_000, len(test)), random_state=C.RANDOM_STATE)
        base_auc = roc_auc_score(samp["target"], prop.score(samp))
        imp = []
        for f in PROPOSED_FEATURES:
            drops = []
            for _ in range(3):
                sh = samp.copy()
                sh[f] = rng.permutation(sh[f].to_numpy())
                drops.append(base_auc - roc_auc_score(sh["target"], prop.score(sh)))
            imp.append(np.mean(drops))
        imp_s = pd.Series(imp, index=PROPOSED_FEATURES).sort_values(ascending=False)
        imp_s.to_csv(C.TABLE_DIR / "feature_importance.csv", header=["auc_drop"])
        print(imp_s.round(4).head(10).to_string())
        E.plot_importance(PROPOSED_FEATURES, imp, "results_6_importance.png",
                          "Permutation importance - proposed SCC detector")

    banner(f"DONE in {time.time() - T0:.0f}s  |  figures -> outputs/figures  "
           f"tables -> outputs/tables")


if __name__ == "__main__":
    sys.exit(main())
