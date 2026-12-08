"""
Live demo helper (run AFTER run_pipeline.py).

    python demo.py                        # storm-day alert report for 11 May 2024 (Gannon)
    python demo.py --date 2024-10-10      # alert report for any date
    python demo.py --norad 48820          # plot one satellite's decay + alerts
    python demo.py --norad 48820 --start 2024-04-20 --end 2024-06-10

The alert report lists the satellites the proposed SCC detector warned about
on the given day, together with its evidence (residual z-score, CUSUM,
altitude-shell coherence, Kp, Dst) - i.e. the "ranked alert with evidence
report" from the decision layer of the architecture (report Fig. 1).
"""
import argparse

import matplotlib.pyplot as plt
import pandas as pd

import config as C

SCORES = C.PROCESSED_DIR / "scc_scores.pkl"


def alert_report(df, date, top=15):
    day = pd.Timestamp(date)
    g = df[df["day"] == day].copy()
    if g.empty:
        print(f"No data for {day.date()}")
        return
    nxt = df[df["day"] == day + pd.Timedelta(days=1)][["norad", "drag_anomaly", "maneuver"]]
    g = g.merge(nxt.rename(columns={"drag_anomaly": "anomaly_next_day",
                                    "maneuver": "maneuver_next_day"}), on="norad", how="left")
    kp, dst = g["kp_max"].iloc[0], g["dst_min"].iloc[0]
    al = g[g["scc_alarm"] == 1].sort_values("scc_score", ascending=False)
    print(f"\n=== SCC early-warning report for {day.date()}  "
          f"(Kp max {kp:.1f}, Dst min {dst:.0f} nT) ===")
    print(f"objects monitored: {len(g):,} | alerts issued: {len(al):,} "
          f"({len(al) / len(g):.1%})")
    conf = al["anomaly_next_day"].dropna()
    if len(conf):
        print(f"alerts confirmed by next-day drag anomaly: {int(conf.sum())}/{len(conf)} "
              f"({conf.mean():.0%})")
    cols = ["norad", "alt", "da_dt", "z_decay", "cusum", "shell_coh", "scc_score",
            "anomaly_next_day"]
    out = al[cols].head(top).rename(columns={
        "alt": "alt_km", "da_dt": "da/dt m/day", "z_decay": "resid_z",
        "shell_coh": "shell_coherence", "scc_score": "risk"})
    print(out.round(3).to_string(index=False))


def plot_object(df, norad, start, end):
    g = df[(df["norad"] == norad) & (df["day"] >= start) & (df["day"] <= end)]
    if g.empty:
        print(f"NORAD {norad} not in sample. Some ids in the sample: "
              f"{sorted(df['norad'].unique())[:20]}")
        return
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    ax[0].plot(g["day"], g["alt"], "-o", ms=3)
    ax[0].set_ylabel("Altitude [km]")
    ax[0].set_title(f"NORAD {norad}: orbital decay and SCC alerts")
    ax[1].plot(g["day"], g["z_decay"], color="tab:green", label="residual z")
    ax[1].plot(g["day"], g["cusum"], color="tab:purple", label="CUSUM")
    ax[1].axhline(C.ANOMALY_Z, ls=":", color="grey")
    a = g[g["drag_anomaly"] == 1]
    ax[1].scatter(a["day"], a["z_decay"], color="red", zorder=3, label="drag anomaly (label)")
    m = g[g["maneuver"]]
    ax[1].scatter(m["day"], [0] * len(m), marker="^", color="black", zorder=3, label="maneuver")
    ax[1].legend(fontsize=8, frameon=False)
    ax[2].bar(g["day"], g["kp_max"], color="lightgrey", label="Kp max")
    ax2 = ax[2].twinx()
    ax2.plot(g["day"], g["scc_score"], color="tab:blue", label="SCC risk score")
    al = g[g["scc_alarm"] == 1]
    ax2.scatter(al["day"], al["scc_score"], color="tab:red", zorder=3, label="alert issued")
    ax2.set_ylabel("risk")
    ax[2].set_ylabel("Kp")
    ax2.legend(fontsize=8, frameon=False, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    out = C.FIG_DIR / f"demo_norad_{norad}.png"
    fig.savefig(out, dpi=140)
    print(f"saved {out.relative_to(C.ROOT)}")
    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2024-05-10")
    ap.add_argument("--norad", type=int)
    ap.add_argument("--start", default="2024-04-25")
    ap.add_argument("--end", default="2024-06-05")
    args = ap.parse_args()
    if not SCORES.exists():
        raise SystemExit("Run `python run_pipeline.py` first.")
    df = pd.read_pickle(SCORES)
    if args.norad:
        plot_object(df, args.norad, args.start, args.end)
    else:
        alert_report(df, args.date)
