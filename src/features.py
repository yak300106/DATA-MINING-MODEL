"""
STEP 3 - Preprocessing, feature engineering and labelling.

Per object, TLEs are aggregated to UTC days and the following are derived:

  a        semi-major axis  a = (mu / n^2)^(1/3)            [km]   (Eq. 2 in report)
  alt      a - R_earth                                       [km]
  da_dt    change of daily-median a over the real elapsed time [m/day]
           (gaps > 3 days are NOT bridged -> NaN)
  edr      normalised energy-dissipation rate  (dE/dt)/|E| = (da/dt)/a   [1/day]
  dbstar   B* relative to its own trailing 7-day median (DeltaB*)
  dincl    |change in inclination|                           [deg/day]

Quiet-time baseline (object specific, causal):
  For each object, a trailing 30-day median and MAD of da_dt computed ONLY over
  quiet days (Kp_max < 3) that were not maneuvers.  Residual z-score
      z_decay = -(da_dt - baseline) / (1.4826 * MAD)
  so z_decay > 0 means the object is decaying FASTER than its own quiet norm.

Labels (rule-based, physics-motivated; see README "Labels"):
  maneuver      da_dt > +MANEUVER_DA_M  (drag can only LOWER an orbit)
  drag_anomaly  z_decay > ANOMALY_Z and no maneuver on day t-1, t, t+1

Novel evidence features (proposed method):
  cusum          one-sided CUSUM of z_decay (reset after maneuvers)
  shell_coh      leave-one-out fraction of OTHER objects in the same 50-km
                 altitude shell whose z_decay > 2 on that day (cross-satellite
                 spatial coherence: storms hit many objects, maneuvers hit one)
  global_coh     same over all objects

Supervised target (early warning):
  y = drag_anomaly on day t+1, using only information available at day t.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C  # noqa: E402
from src import space_weather  # noqa: E402

SEC_PER_DAY = 86400.0


def daily_aggregate(tle: pd.DataFrame) -> pd.DataFrame:
    n_rad_s = tle["n"].to_numpy() * 2 * np.pi / SEC_PER_DAY
    tle = tle.assign(a=(C.MU_EARTH / n_rad_s ** 2) ** (1 / 3),
                     day=tle["epoch"].dt.tz_convert(None).dt.normalize())
    g = tle.groupby(["norad", "day"], sort=True)
    d = g.agg(a=("a", "median"), bstar=("bstar", "median"), incl=("incl", "median"),
              ecc=("ecc", "median"), n_tle=("a", "size"),
              epoch_jd=("epoch_jd", "median")).reset_index()
    d["alt"] = d["a"] - C.R_EARTH
    return d


def object_features(d: pd.DataFrame, sw: pd.DataFrame) -> pd.DataFrame:
    d = d.sort_values(["norad", "day"]).reset_index(drop=True)
    grp = d.groupby("norad", sort=False)

    dt = grp["epoch_jd"].diff()
    da_km = grp["a"].diff()
    valid = (dt > 0.2) & (dt <= 3.0)
    d["gap_days"] = dt
    d["da_dt"] = np.where(valid, da_km * 1000.0 / dt, np.nan)          # m/day
    d["edr"] = d["da_dt"] / 1000.0 / d["a"]                              # 1/day
    d["dincl"] = np.where(valid, grp["incl"].diff().abs() / dt, np.nan)
    bmed = grp["bstar"].transform(lambda s: s.rolling(7, min_periods=3).median().shift(1))
    d["dbstar"] = (d["bstar"] - bmed) / (bmed.abs() + 1e-5)
    d["dbstar"] = d["dbstar"].clip(-20, 20)
    d["log_bstar"] = np.sign(d["bstar"]) * np.log10(1 + np.abs(d["bstar"]) * 1e5)

    # ----- join space weather (same UTC day)
    d = d.merge(sw, left_on="day", right_index=True, how="left")

    # ----- maneuver flag
    d["maneuver"] = d["da_dt"] > C.MANEUVER_DA_M

    # ----- causal object-specific quiet-time baseline
    # Uses the object's last 20 QUIET, non-maneuver days (strictly before t),
    # carried forward through active periods so storms never erase the baseline.
    quiet_ok = d["quiet"].fillna(False) & ~d["maneuver"] & d["da_dt"].notna()
    q = d.loc[quiet_ok, ["norad", "da_dt"]]
    qg = q.groupby("norad", sort=False)["da_dt"]
    q_med = qg.transform(lambda s: s.rolling(20, min_periods=8).median())
    q_mad = (q["da_dt"] - q_med).abs().groupby(q["norad"], sort=False).transform(
        lambda s: s.rolling(20, min_periods=8).median())
    d["base_med"] = q_med.reindex(d.index)
    d["base_mad"] = q_mad.reindex(d.index)
    grp = d.groupby("norad", sort=False)
    # value available at end of day t-1 (ffill within object, then shift by one row)
    for col in ("base_med", "base_mad"):
        d[col] = grp[col].transform(lambda s: s.ffill(limit=120).shift(1))
    # noise floor: TLE-fit noise in daily a is ~ tens of metres
    sigma = (1.4826 * d["base_mad"]).clip(lower=15.0)
    d["z_decay"] = -(d["da_dt"] - d["base_med"]) / sigma
    d["z_decay"] = d["z_decay"].clip(-30, 30)

    # ----- labels
    grp = d.groupby("norad", sort=False)
    man_near = (d["maneuver"] | grp["maneuver"].shift(1, fill_value=False)
                | grp["maneuver"].shift(-1, fill_value=False))
    d["drag_anomaly"] = ((d["z_decay"] > C.ANOMALY_Z) & ~man_near).astype(float)
    d.loc[d["z_decay"].isna(), "drag_anomaly"] = np.nan

    # ----- CUSUM (one-sided, toward faster decay), reset on maneuvers / gaps
    d["cusum"] = _cusum(d)

    # ----- cross-satellite coherence (leave-one-out)
    d["shell"] = (d["alt"] // C.SHELL_WIDTH_KM).astype(int)
    hit = (d["z_decay"] > 2).astype(float).where(d["z_decay"].notna())
    d["_hit"] = hit
    for key, col in (("shell", "shell_coh"), (None, "global_coh")):
        keys = ["day", "shell"] if key else ["day"]
        s = d.groupby(keys)["_hit"].transform("sum")
        c = d.groupby(keys)["_hit"].transform("count")
        own = d["_hit"].fillna(0)
        own_c = d["_hit"].notna().astype(float)
        d[col] = ((s - own) / (c - own_c)).where(c - own_c >= 3)
    d = d.drop(columns=["_hit"])

    # ----- trend features (past information only)
    grp = d.groupby("norad", sort=False)
    d["da_dt_lag1"] = grp["da_dt"].shift(1)
    d["z_decay_lag1"] = grp["z_decay"].shift(1)
    d["z_decay_3d"] = grp["z_decay"].transform(lambda s: s.rolling(3, min_periods=1).mean())

    # ----- supervised target: anomaly on the NEXT daily record (t+1 day)
    nxt_day = grp["day"].shift(-1)
    d["target"] = grp["drag_anomaly"].shift(-1)
    d.loc[(nxt_day - d["day"]) != pd.Timedelta(days=1), "target"] = np.nan
    d["target_maneuver"] = grp["maneuver"].shift(-1)
    return d


def _cusum(d: pd.DataFrame) -> np.ndarray:
    z = d["z_decay"].to_numpy()
    man = d["maneuver"].to_numpy()
    obj = d["norad"].to_numpy()
    out = np.zeros(len(d))
    s, prev = 0.0, None
    for i in range(len(d)):
        if obj[i] != prev:
            s, prev = 0.0, obj[i]
        if man[i] or np.isnan(z[i]):
            s = 0.0
        else:
            s = max(0.0, s + z[i] - C.CUSUM_K)
            s = min(s, 50.0)
        out[i] = s
    return out


def build(force: bool = False) -> pd.DataFrame:
    if C.DAILY_FILE.exists() and not force:
        return pd.read_pickle(C.DAILY_FILE)
    print("[3/5] Feature engineering ...")
    tle = pd.read_pickle(C.TLE_SAMPLE_FILE)
    sw = pd.read_pickle(C.SW_FILE) if C.SW_FILE.exists() else space_weather.build_daily()
    d = daily_aggregate(tle)
    d = d[(d["alt"] >= C.ALT_MIN_KM) & (d["alt"] <= C.ALT_MAX_KM)]
    cover = d.groupby("norad")["day"].transform("size")
    d = d[cover >= C.MIN_DAYS_COVERAGE]
    print(f"  daily records: {len(d):,}  objects: {d['norad'].nunique():,}")
    d = object_features(d, sw)
    d.to_pickle(C.DAILY_FILE)
    lab = d["drag_anomaly"].dropna()
    print(f"  labelled days: {len(lab):,} | drag anomalies: {int(lab.sum()):,} "
          f"({lab.mean():.2%}) | maneuver days: {int(d['maneuver'].sum()):,}")
    print(f"  saved -> {C.DAILY_FILE.relative_to(C.ROOT)}")
    return d


if __name__ == "__main__":
    build(force=True)
