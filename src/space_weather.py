"""
STEP 2 - Space-weather indices (Kp, ap, Dst, F10.7) from NASA OMNI2.

Source: NASA SPDF OMNIWeb low-resolution (hourly) yearly files
        https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_YYYY.dat
Columns used (1-based, per OMNI2 format doc):
    1 year, 2 day-of-year, 3 hour, 39 Kp*10, 41 Dst [nT], 50 ap, 51 F10.7 [sfu]
Fill values (99, 99999, 999, 999.9) are converted to NaN and NOT interpolated
across long gaps. Hourly data are aggregated to UTC days.
"""
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C  # noqa: E402

URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{y}.dat"
YEARS = (2023, 2024, 2025)


def download(years=YEARS):
    for y in years:
        f = C.SW_DIR / f"omni2_{y}.dat"
        if f.exists() and f.stat().st_size > 1e6:
            continue
        url = URL.format(y=y)
        print(f"  downloading {url}")
        try:
            urllib.request.urlretrieve(url, f)
        except Exception:  # python.org builds on macOS often lack SSL certs -> use curl
            subprocess.run(["curl", "-sSfL", "-o", str(f), url], check=True)


def load_hourly(years=YEARS) -> pd.DataFrame:
    frames = []
    for y in years:
        f = C.SW_DIR / f"omni2_{y}.dat"
        if not f.exists():
            continue
        raw = np.loadtxt(f, usecols=(0, 1, 2, 38, 40, 49, 50))
        df = pd.DataFrame(raw, columns=["year", "doy", "hour", "kp10", "dst", "ap", "f107"])
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["time"] = (pd.to_datetime(df["year"].astype(int).astype(str), format="%Y", utc=True)
                  + pd.to_timedelta(df["doy"] - 1, unit="D")
                  + pd.to_timedelta(df["hour"], unit="h"))
    df["kp"] = df["kp10"].where(df["kp10"] < 99) / 10.0
    df["dst"] = df["dst"].where(df["dst"] < 99999)
    df["ap"] = df["ap"].where(df["ap"] < 999)
    df["f107"] = df["f107"].where(df["f107"] < 999)
    return df[["time", "kp", "dst", "ap", "f107"]]


def build_daily() -> pd.DataFrame:
    download()
    h = load_hourly().set_index("time")
    d = pd.DataFrame({
        "kp_max": h["kp"].resample("1D").max(),
        "kp_mean": h["kp"].resample("1D").mean(),
        "ap_mean": h["ap"].resample("1D").mean(),
        "dst_min": h["dst"].resample("1D").min(),
        "f107": h["f107"].resample("1D").mean(),
    })
    d["f107_81"] = d["f107"].rolling(81, min_periods=40, center=False).mean()
    d["kp_max_lag1"] = d["kp_max"].shift(1)
    d["dst_min_lag1"] = d["dst_min"].shift(1)
    d["d_dst"] = d["dst_min"] - d["dst_min_lag1"]          # storm onset signal
    d["ap_3day"] = d["ap_mean"].rolling(3, min_periods=1).sum()  # cumulative heating
    d["quiet"] = d["kp_max"] < C.QUIET_KP_MAX
    d.index = d.index.tz_convert(None).normalize()
    d.index.name = "day"
    d.to_pickle(C.SW_FILE)
    return d


if __name__ == "__main__":
    d = build_daily()
    print(d.loc["2024-05-08":"2024-05-14"].round(1))
