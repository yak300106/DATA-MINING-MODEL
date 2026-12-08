"""
STEP 5 - Evaluation metrics and result figures.

Five main metrics (as required): Accuracy, Precision, Recall, F1-score, ROC-AUC.
Supporting metrics: False-alarm rate (FPR), MCC, PR-AUC, storm-window recall,
quiet-day false-alarm rate, and event-level lead time.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (accuracy_score, average_precision_score,  # noqa: E402
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve, precision_recall_curve)

import config as C  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
PALETTE = ["#2a78d6", "#e34948", "#1baa7a", "#eda128", "#8c5ad6", "#555555"]


def metrics(y, pred, score):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y, score),
        "FAR (FPR)": fp / (fp + tn),
        "MCC": matthews_corrcoef(y, pred),
        "PR-AUC": average_precision_score(y, score),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


def storm_and_quiet(df, pred):
    """Recall inside storm windows and false-alarm rate on quiet (Kp<3) days."""
    y = df["target"].to_numpy(int)
    nxt = df["day"] + pd.Timedelta(days=1)
    in_storm = np.zeros(len(df), bool)
    for a, b in C.STORM_WINDOWS.values():
        in_storm |= ((nxt >= a) & (nxt <= b)).to_numpy()
    quiet = (df["kp_max"] < C.QUIET_KP_MAX).to_numpy()
    sr = pred[in_storm & (y == 1)].mean() if (in_storm & (y == 1)).any() else np.nan
    qf = pred[quiet & (y == 0)].mean()
    return {"Storm recall": sr, "Quiet-day FAR": qf}


def lead_time(df, pred):
    """Event-level lead time for each storm window and object:
    first alarm (within 48 h before) vs first labelled anomaly date (days)."""
    rows = []
    d = df.assign(pred=pred, nxt=df["day"] + pd.Timedelta(days=1))
    for name, (a, b) in C.STORM_WINDOWS.items():
        lo, hi = pd.Timestamp(a) - pd.Timedelta(days=3), pd.Timestamp(b)
        w = d[(d["nxt"] >= lo) & (d["nxt"] <= hi)]
        for norad, g in w.groupby("norad"):
            ev = g.loc[g["target"] == 1, "nxt"]
            if ev.empty:
                continue
            first_event = ev.min()
            # only alarms issued in the 48 h before the first anomaly count
            ok = (g["pred"] == 1) & (g["nxt"] <= first_event) & \
                 (g["nxt"] >= first_event - pd.Timedelta(days=1))
            al = g.loc[ok, "day"]
            rows.append({"storm": name, "norad": norad, "detected": not al.empty,
                         "lead_days": (first_event - al.min()).days if not al.empty else np.nan})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- plots
def plot_metric_bars(res, fname):
    cols = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    r = res[cols]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    w = 0.8 / len(r)
    x = np.arange(len(cols))
    for i, (name, row) in enumerate(r.iterrows()):
        ax.bar(x + i * w - 0.4 + w / 2, row.values, w, label=name,
               color=PALETTE[i % len(PALETTE)])
    ax.set_xticks(x, cols)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (test set)")
    ax.set_title("Model comparison - next-day drag-anomaly warning (test: May 2024 - Dec 2025)")
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / fname, bbox_inches="tight")
    plt.close(fig)


def plot_curves(curves, fname):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for i, (name, (y, s)) in enumerate(curves.items()):
        fpr, tpr, _ = roc_curve(y, s)
        pr, rc, _ = precision_recall_curve(y, s)
        c = PALETTE[i % len(PALETTE)]
        axes[0].plot(fpr, tpr, color=c, lw=1.6, label=f"{name} ({roc_auc_score(y, s):.3f})")
        axes[1].plot(rc, pr, color=c, lw=1.6, label=f"{name} ({average_precision_score(y, s):.3f})")
    axes[0].plot([0, 1], [0, 1], ":", color="grey")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (AUC)")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curves (AP)")
    for a in axes:
        a.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / fname, bbox_inches="tight")
    plt.close(fig)


def plot_confusions(cms, fname):
    n = len(cms)
    fig, axes = plt.subplots(1, n, figsize=(3.1 * n, 3.0))
    for ax, (name, cm) in zip(np.atleast_1d(axes), cms.items()):
        cmn = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n({cmn[i, j]:.0%})", ha="center", va="center",
                        fontsize=8, color="white" if cmn[i, j] > 0.5 else "black")
        ax.set_xticks([0, 1], ["Normal", "Anomaly"])
        ax.set_yticks([0, 1], ["Normal", "Anomaly"])
        ax.set_xlabel("Predicted")
        ax.set_title(name, fontsize=8.5)
    np.atleast_1d(axes)[0].set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / fname, bbox_inches="tight")
    plt.close(fig)


def plot_importance(names, values, fname, title):
    order = np.argsort(values)
    fig, ax = plt.subplots(figsize=(6.5, 0.28 * len(names) + 1))
    ax.barh(np.array(names)[order], np.array(values)[order], color=PALETTE[0])
    ax.set_xlabel("Mean drop in ROC-AUC when feature is permuted")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / fname, bbox_inches="tight")
    plt.close(fig)


def plot_storm_case(df_all, score_col, alarm_col, sw, fname,
                    window=("2024-05-01", "2024-05-25"), title="Gannon storm"):
    d = df_all[(df_all["day"] >= window[0]) & (df_all["day"] <= window[1])]
    daily = d.groupby("day").agg(anom=("drag_anomaly", "mean"),
                                 alarm=(alarm_col, "mean"),
                                 coh=("global_coh", "mean"),
                                 z=("z_decay", "median"))
    # alarm on day t is a forecast for t+1 -> shift for visual alignment
    daily["alarm_for_day"] = daily["alarm"].shift(1)
    s = sw.loc[window[0]:window[1]]
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axes[0].bar(s.index, s["kp_max"], color=np.where(s["kp_max"] >= 5, PALETTE[1], PALETTE[0]))
    axes[0].set_ylabel("Kp (daily max)")
    ax2 = axes[0].twinx()
    ax2.plot(s.index, s["dst_min"], color="black", lw=1.2)
    ax2.set_ylabel("Dst min [nT]")
    axes[0].set_title(f"{title}: space weather, fleet response and early warnings")
    axes[1].plot(daily.index, daily["z"], color=PALETTE[2], lw=1.8, label="median decay z-score")
    axes[1].axhline(0, color="grey", lw=0.6)
    axes[1].set_ylabel("Residual z")
    axes[1].legend(frameon=False, fontsize=8)
    axes[2].plot(daily.index, daily["anom"] * 100, color=PALETTE[1], lw=2, label="objects with drag anomaly (label)")
    axes[2].plot(daily.index, daily["alarm_for_day"] * 100, color=PALETTE[0], lw=2, ls="--",
                 label="objects warned the day before (SCC)")
    axes[2].set_ylabel("% of objects")
    axes[2].legend(frameon=False, fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / fname, bbox_inches="tight")
    plt.close(fig)
