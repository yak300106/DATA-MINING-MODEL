"""
Exploratory data analysis (report Section III-D EDA plan):
coverage, inter-record intervals, distributions, aligned time series with storm
windows, correlations (Pearson + Spearman), lagged association and
storm-vs-quiet comparison.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from src.evaluate import PALETTE  # noqa: E402


def run(tle, d, sw):
    out = {}
    # ---------------- coverage / cadence
    gaps = tle.groupby("norad")["epoch_jd"].diff().dropna() * 24
    per_obj = d.groupby("norad")["day"].size()
    out["objects"] = int(d["norad"].nunique())
    out["tle_rows"] = int(len(tle))
    out["daily_rows"] = int(len(d))
    out["median_tle_gap_h"] = float(gaps.median())
    out["median_days_per_object"] = float(per_obj.median())
    out["missing_da_dt_pct"] = float(d["da_dt"].isna().mean() * 100)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].hist(gaps.clip(upper=72), bins=72, color=PALETTE[0])
    axes[0].set(xlabel="Hours between consecutive TLEs (clipped 72 h)", ylabel="Count",
                title="TLE cadence")
    axes[1].hist(per_obj, bins=40, color=PALETTE[2])
    axes[1].set(xlabel="Daily records per object", ylabel="Objects", title="Coverage per object")
    axes[2].hist(d["alt"], bins=60, color=PALETTE[4])
    axes[2].set(xlabel="Mean altitude [km]", ylabel="Object-days", title="Altitude distribution")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "eda_1_coverage.png", bbox_inches="tight")
    plt.close(fig)

    # ---------------- distributions
    cols = [("da_dt", "da/dt [m/day]", (-400, 100)), ("z_decay", "Residual z (decay)", (-10, 15)),
            ("dbstar", "ΔB* (rel. 7-day median)", (-3, 5)), ("kp_max", "Kp daily max", (0, 9)),
            ("dst_min", "Dst daily min [nT]", (-420, 40)), ("f107", "F10.7 [sfu]", (60, 350))]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6))
    for ax, (c, lab, rng) in zip(axes.ravel(), cols):
        src = sw if c in ("kp_max", "dst_min", "f107") else d
        v = src[c].dropna()
        ax.hist(v.clip(*rng), bins=60, color=PALETTE[0])
        ax.set(xlabel=lab, title=f"{c}  (median {v.median():.2f})")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "eda_2_distributions.png", bbox_inches="tight")
    plt.close(fig)

    # ---------------- aligned UTC time series with storm windows
    fleet = d.groupby("day").agg(z=("z_decay", "median"), anom=("drag_anomaly", "mean"),
                                 dadt=("da_dt", "median"))
    fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
    axes[0].plot(sw.index, sw["f107"], color=PALETTE[3], lw=0.8)
    axes[0].set_ylabel("F10.7")
    axes[1].bar(sw.index, sw["kp_max"], color=np.where(sw["kp_max"] >= 6, PALETTE[1], PALETTE[0]), width=1)
    axes[1].set_ylabel("Kp max")
    axes[2].plot(fleet.index, fleet["dadt"], color=PALETTE[2], lw=0.8)
    axes[2].set_ylabel("Fleet median\nda/dt [m/day]")
    axes[3].plot(fleet.index, fleet["anom"] * 100, color=PALETTE[1], lw=0.8)
    axes[3].set_ylabel("% objects with\ndrag anomaly")
    for ax in axes:
        for a, b in C.STORM_WINDOWS.values():
            ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=PALETTE[1], alpha=0.15)
        ax.axvspan(pd.Timestamp(C.QUIET_CONTROL[0]), pd.Timestamp(C.QUIET_CONTROL[1]),
                   color=PALETTE[2], alpha=0.08)
    axes[0].set_title("Space weather vs fleet orbital decay (red = storm windows, green = Q3-2023 quiet control)")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "eda_3_timeseries.png", bbox_inches="tight")
    plt.close(fig)

    # ---------------- correlations (fleet-daily level)
    j = fleet.join(sw[["kp_max", "ap_mean", "dst_min", "f107", "ap_3day"]], how="inner")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, meth in zip(axes, ("pearson", "spearman")):
        cm = j.corr(method=meth)
        ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(cm)), cm.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(cm)), cm.columns)
        for a in range(len(cm)):
            for b in range(len(cm)):
                ax.text(b, a, f"{cm.iloc[a, b]:.2f}", ha="center", va="center", fontsize=7)
        ax.set_title(f"{meth.title()} correlation (daily fleet level)")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "eda_4_correlation.png", bbox_inches="tight")
    plt.close(fig)

    # ---------------- lagged association: Kp(t) vs fleet anomaly rate(t+lag)
    lags = range(-3, 6)
    lag_corr = [j["kp_max"].corr(j["anom"].shift(-L), method="spearman") for L in lags]
    out["best_lag_days"] = int(list(lags)[int(np.nanargmax(lag_corr))])

    # ---------------- anomaly rate vs Kp + storm/quiet comparison by altitude band
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    axes[0].bar(list(lags), lag_corr, color=PALETTE[0])
    axes[0].set(xlabel="Lag (days): Kp(t) vs anomaly rate(t+lag)", ylabel="Spearman ρ",
                title="Lagged association")
    bins = [0, 2, 3, 4, 5, 6, 7, 9.1]
    r = d.groupby(pd.cut(d["kp_max"], bins), observed=True)["drag_anomaly"].mean() * 100
    axes[1].bar([str(i) for i in r.index], r.values, color=PALETTE[1])
    axes[1].set(xlabel="Kp daily max", ylabel="% object-days anomalous", title="Anomaly rate vs Kp")
    axes[1].tick_params(axis="x", rotation=30)
    band = pd.cut(d["alt"], [250, 450, 550, 650, 800, 1000])
    storm = np.where(d["kp_max"] >= 6, "Storm (Kp≥6)", "Quiet (Kp<3)")
    sub = d.assign(band=band, cond=storm)[(d["kp_max"] >= 6) | (d["kp_max"] < 3)]
    t = sub.groupby(["band", "cond"], observed=True)["da_dt"].median().unstack()
    t.plot.bar(ax=axes[2], color=[PALETTE[0], PALETTE[1]], rot=30)
    axes[2].set(xlabel="Altitude band [km]", ylabel="Median da/dt [m/day]",
                title="Storm vs quiet decay by altitude")
    axes[2].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "eda_5_storm_vs_quiet.png", bbox_inches="tight")
    plt.close(fig)

    pd.Series(out).to_csv(C.TABLE_DIR / "eda_summary.csv", header=["value"])
    return out
