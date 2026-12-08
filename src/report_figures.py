"""
Column-width (3.5 in) figures for the IEEE two-column report.
Run after run_pipeline.py:   python3 -m src.report_figures
Writes outputs/report_figures/fig*.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (roc_curve, precision_recall_curve,  # noqa: E402
                             roc_auc_score, average_precision_score)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C  # noqa: E402

OUT = C.OUT_DIR / "report_figures"
OUT.mkdir(exist_ok=True)
W = 3.5
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.3,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "savefig.dpi": 300, "lines.linewidth": 1.0,
})
COL = {"Decision Tree": "#2a78d6", "K-NN": "#e34948", "Naive Bayes": "#1baa7a",
       "SVM (RBF)": "#eda128", "Proposed: SCC detector": "#8c5ad6",
       "CUSUM rule (unsupervised)": "#777777"}
SHORT = {"Proposed: SCC detector": "Proposed SCC", "CUSUM rule (unsupervised)": "CUSUM rule"}


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_architecture():
    fig, ax = plt.subplots(figsize=(W, 4.3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 13)
    ax.axis("off")
    layers = [("DATA LAYER", 13.0, 9.9, "#dbe8fb"), ("PROCESSING LAYER", 9.6, 4.7, "#dcf3e8"),
              ("DECISION LAYER", 4.4, 0.0, "#fdebd3")]
    label_x = {"DATA LAYER": 5.0, "PROCESSING LAYER": 5.0, "DECISION LAYER": 3.42}
    for name, top, bot, c in layers:
        ax.add_patch(FancyBboxPatch((0.05, bot + 0.05), 9.9, top - bot - 0.15,
                                    boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc=c, ec="none", alpha=0.6))
        ax.text(label_x[name], top - 0.17, name, fontsize=6.0, fontweight="bold",
                va="top", ha="center", color="#333")
    boxes = {
        "tle": (0.4, 10.3, 4.3, 1.9, "TLE archives 2023-2025\n56.2 M TLE pairs\n(streamed from zip)"),
        "sw": (5.3, 10.3, 4.3, 1.9, "NASA OMNI2 hourly\nKp, ap, Dst, F10.7"),
        "pre": (0.4, 7.0, 9.2, 1.9, "Preprocessing: LEO sample, UTC epochs, dedupe, daily\n"
                                     "aggregation, gap rule (>3 d not bridged); features a, da/dt,\n"
                                     "EDR, ΔB*, Δi; space weather aligned per UTC day"),
        "base": (0.4, 5.0, 2.9, 1.6, "Quiet-time\nbaseline\n(Kp<3, per object)"),
        "cus": (3.55, 5.0, 2.9, 1.6, "Residual z +\none-sided\nCUSUM"),
        "coh": (6.7, 5.0, 2.9, 1.6, "Shell / fleet\ncoherence\n(leave-one-out)"),
        "gb": (0.4, 2.3, 9.2, 1.6, "Gradient-boosted trees on evidence vector\n"
                                    "(threshold tuned on later validation window)"),
        "out": (0.4, 0.35, 9.2, 1.5, "Ranked next-day alerts + evidence report\n"
                                      "(z, CUSUM, coherence, Kp, Dst)"),
    }
    for k, (x, y, w, h, t) in boxes.items():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.2",
                                    fc="white", ec="#444", lw=0.6))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=5.8, linespacing=1.25)
    arr = dict(arrowstyle="-|>", lw=0.6, color="#333", mutation_scale=6)
    for (x0, y0), (x1, y1) in [((2.55, 10.3), (2.55, 8.9)), ((7.45, 10.3), (7.45, 8.9)),
                               ((1.85, 7.0), (1.85, 6.6)), ((5.0, 7.0), (5.0, 6.6)),
                               ((8.15, 7.0), (8.15, 6.6)), ((3.3, 5.8), (3.55, 5.8)),
                               ((1.85, 5.0), (1.85, 3.9)), ((5.0, 5.0), (5.0, 3.9)),
                               ((8.15, 5.0), (8.15, 3.9)), ((5.0, 2.3), (5.0, 1.85))]:
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=arr)
    save(fig, "fig1_architecture.png")


def fig_timeseries(d, sw):
    fleet = d.groupby("day")["drag_anomaly"].mean() * 100
    fig, ax = plt.subplots(2, 1, figsize=(W, 2.5), sharex=True)
    ax[0].bar(sw.index, sw["kp_max"], width=1.0,
              color=np.where(sw["kp_max"] >= 6, "#e34948", "#2a78d6"))
    ax[0].set_ylabel("Kp (daily max)")
    ax[1].plot(fleet.index, fleet.values, color="#e34948", lw=0.6)
    ax[1].set_ylabel("Objects with\ndrag anomaly [%]")
    for a in ax:
        a.axvspan(pd.Timestamp(C.QUIET_CONTROL[0]), pd.Timestamp(C.QUIET_CONTROL[1]),
                  color="#1baa7a", alpha=0.12, lw=0)
        a.axvline(pd.Timestamp(C.TRAIN_END), color="k", ls="--", lw=0.6)
        a.axvline(pd.Timestamp(C.VAL_END), color="k", ls="--", lw=0.6)
    ax[0].text(pd.Timestamp("2023-06-15"), 9.3, "train", ha="center", fontsize=6)
    ax[0].text(pd.Timestamp("2024-02-28"), 9.3, "val", ha="center", fontsize=6)
    ax[0].text(pd.Timestamp("2025-03-01"), 9.3, "test", ha="center", fontsize=6)
    ax[0].set_ylim(0, 10)
    fig.autofmt_xdate()
    fig.tight_layout(h_pad=0.3)
    save(fig, "fig2_timeseries.png")


def fig_kp_relation(d, sw):
    fleet = d.groupby("day")["drag_anomaly"].mean().to_frame("anom").join(sw)
    lags = list(range(-3, 6))
    rho = [fleet["kp_max"].corr(fleet["anom"].shift(-L), method="spearman") for L in lags]
    bins = [0, 2, 3, 4, 5, 6, 7, 9.1]
    lab = ["0-2", "2-3", "3-4", "4-5", "5-6", "6-7", "7-9"]
    r = d.groupby(pd.cut(d["kp_max"], bins), observed=True)["drag_anomaly"].mean() * 100
    fig, ax = plt.subplots(1, 2, figsize=(W, 1.6))
    ax[0].bar(lab, r.values, color="#e34948")
    ax[0].set(xlabel="Kp (daily max)", ylabel="Anomalous object-days [%]")
    ax[0].tick_params(axis="x", rotation=45)
    ax[1].bar(lags, rho, color=["#8c5ad6" if L == 1 else "#2a78d6" for L in lags])
    ax[1].set(xlabel="Lag L [days]", ylabel=r"Spearman $\rho$")
    ax[0].set_title("(a)", loc="left")
    ax[1].set_title("(b)", loc="left")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig3_kp_relation.png")


def fig_alt(d):
    band = pd.cut(d["alt"], [250, 450, 550, 650, 800, 1000],
                  labels=["250-450", "450-550", "550-650", "650-800", "800-1000"])
    sel = (d["kp_max"] >= 6) | (d["kp_max"] < 3)
    sub = pd.DataFrame({"band": band[sel], "cond": np.where(d.loc[sel, "kp_max"] >= 6,
                                                            "Storm (Kp≥6)", "Quiet (Kp<3)"),
                        "dadt": d.loc[sel, "da_dt"]})
    t = sub.groupby(["band", "cond"], observed=True)["dadt"].median().unstack()
    fig, ax = plt.subplots(figsize=(W, 1.7))
    x = np.arange(len(t))
    ax.bar(x - 0.2, t["Quiet (Kp<3)"], 0.4, color="#2a78d6", label="Quiet (Kp<3)")
    ax.bar(x + 0.2, t["Storm (Kp≥6)"], 0.4, color="#e34948", label="Storm (Kp≥6)")
    ax.set_xticks(x, t.index)
    ax.set(xlabel="Altitude band [km]", ylabel="Median da/dt [m/day]")
    ax.axhline(0, color="k", lw=0.5)
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "fig4_altitude.png")
    return t


def fig_roc_pr(ts):
    y = ts["y"]
    fig, ax = plt.subplots(1, 2, figsize=(W, 1.85))
    for name, s in ts["scores"].items():
        if name.startswith("CUSUM"):
            continue
        fpr, tpr, _ = roc_curve(y, s)
        p, r, _ = precision_recall_curve(y, s)
        lw = 1.3 if name.startswith("Proposed") else 0.8
        ax[0].plot(fpr, tpr, color=COL[name], lw=lw, label=SHORT.get(name, name))
        ax[1].plot(r, p, color=COL[name], lw=lw)
    ax[0].plot([0, 1], [0, 1], ":", color="grey", lw=0.6)
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate")
    ax[1].set(xlabel="Recall", ylabel="Precision", ylim=(0, 1))
    ax[0].legend(frameon=False, loc="lower right", fontsize=5.6)
    ax[0].set_title("(a) ROC", loc="left")
    ax[1].set_title("(b) Precision-recall", loc="left")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig5_roc_pr.png")


def fig_case(scc, sw):
    a, b = "2024-05-01", "2024-05-25"
    g = scc[(scc["day"] >= a) & (scc["day"] <= b)]
    daily = g.groupby("day").agg(anom=("drag_anomaly", "mean"), alarm=("scc_alarm", "mean"))
    daily["warn"] = daily["alarm"].shift(1)
    s = sw.loc[a:b]
    fig, ax = plt.subplots(2, 1, figsize=(W, 2.4), sharex=True)
    ax[0].bar(s.index, s["kp_max"], color=np.where(s["kp_max"] >= 5, "#e34948", "#2a78d6"))
    ax[0].set_ylabel("Kp (daily max)")
    t = ax[0].twinx()
    t.plot(s.index, s["dst_min"], color="k", lw=0.9)
    t.set_ylabel("Dst min [nT]")
    t.spines["right"].set_visible(True)
    ax[1].plot(daily.index, daily["anom"] * 100, color="#e34948", lw=1.3,
               label="Objects with drag anomaly (label)")
    ax[1].plot(daily.index, daily["warn"] * 100, color="#2a78d6", lw=1.3, ls="--",
               label="Objects warned on previous day (SCC)")
    ax[1].set_ylabel("Objects [%]")
    ax[1].set_ylim(0, 58)
    ax[1].legend(frameon=False, loc="upper right", fontsize=5.8)
    fig.autofmt_xdate()
    fig.tight_layout(h_pad=0.3)
    save(fig, "fig6_gannon.png")


def fig_importance():
    imp = pd.read_csv(C.TABLE_DIR / "feature_importance.csv", index_col=0)["auc_drop"]
    imp = imp.sort_values().tail(12)
    novel = {"z_decay", "z_decay_lag1", "z_decay_3d", "cusum", "shell_coh", "global_coh",
             "kp_max_lag1", "d_dst", "ap_3day", "f107_81", "base_med", "da_dt_lag1"}
    fig, ax = plt.subplots(figsize=(W, 2.0))
    ax.barh(imp.index, imp.values, color=["#8c5ad6" if i in novel else "#2a78d6" for i in imp.index])
    ax.set_xlabel("Mean drop in ROC-AUC when permuted")
    fig.tight_layout()
    save(fig, "fig7_importance.png")


def main():
    d = pd.read_pickle(C.DAILY_FILE)
    sw = pd.read_pickle(C.SW_FILE)
    fig_architecture()
    fig_timeseries(d, sw)
    fig_kp_relation(d, sw)
    t = fig_alt(d)
    print(t.round(1))
    ts = pd.read_pickle(C.PROCESSED_DIR / "test_scores.pkl")
    fig_roc_pr(ts)
    fig_case(pd.read_pickle(C.PROCESSED_DIR / "scc_scores.pkl"), sw)
    fig_importance()
    print("saved ->", OUT.relative_to(C.ROOT))


if __name__ == "__main__":
    main()
