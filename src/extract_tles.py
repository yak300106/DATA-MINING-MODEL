"""
STEP 1 - Stream the raw TLE zip archives and extract a reproducible LEO sample.

The yearly files are 2-3 GB each, so they are streamed line-by-line straight out
of the zip (never fully unpacked). Each TLE pair is parsed with fixed-width
slicing (per the CelesTrak / Space-Track format spec) and kept only if:
  * NORAD id % SAMPLE_MOD == 0      (deterministic object sample)
  * mean motion >= 11.25 rev/day    (LEO)
  * eccentricity < MAX_ECC          (near circular)
The three years are processed in parallel (one process per file).

Run:  python -m src.extract_tles
"""
import io
import sys
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C  # noqa: E402

COLS = ["norad", "epoch_jd", "ndot", "bstar", "incl", "raan", "ecc",
        "argp", "mean_anom", "n"]


def _tle_exp(field: str) -> float:
    """Parse TLE 'assumed decimal' exponent fields such as ' 75006-4' -> 0.75006e-4."""
    field = field.strip()
    if not field:
        return 0.0
    sign = -1.0 if field[0] == "-" else 1.0
    field = field.lstrip("+-")
    mant, exp = field[:-2], field[-2:]
    try:
        return sign * float("0." + mant) * 10 ** int(exp)
    except ValueError:
        return np.nan


def _epoch_to_jd(yy: int, doy: float) -> float:
    """TLE epoch (2-digit year + fractional day-of-year) -> Julian date."""
    year = 2000 + yy if yy < 57 else 1900 + yy
    # JD of Jan 0.0 of `year`
    a = (14 - 1) // 12
    y = year + 4800 - a
    m = 1 + 12 * a - 3
    jdn = 1 + (153 * m + 2) // 5 + 365 * y + y // 4 - y // 100 + y // 400 - 32045
    return jdn - 1.5 + doy  # Jan 1 00:00 -> jdn-0.5; day-of-year starts at 1


def extract_one(zip_path: str):
    zip_path = Path(zip_path)
    t0 = time.time()
    rows = []
    n_pairs = 0
    mod = C.SAMPLE_MOD
    with zipfile.ZipFile(zip_path) as z:
        name = [n for n in z.namelist() if not n.startswith("__MACOSX")
                and not n.endswith("/")][0]
        with z.open(name) as fh:
            line1 = None
            for raw in io.TextIOWrapper(fh, encoding="ascii", errors="replace"):
                c = raw[:1]
                if c == "1":
                    line1 = raw
                    continue
                if c != "2" or line1 is None:
                    continue
                l1, l2 = line1, raw
                line1 = None
                n_pairs += 1
                try:
                    norad = int(l2[2:7])
                except ValueError:
                    continue            # alpha-5 / malformed ids are skipped
                if norad % mod:
                    continue
                try:
                    n = float(l2[52:63])
                    if n < C.MIN_MEAN_MOTION:
                        continue
                    ecc = float("0." + l2[26:33].strip())
                    if ecc >= C.MAX_ECC:
                        continue
                    if int(l1[2:7]) != norad:
                        continue
                    rows.append((
                        norad,
                        _epoch_to_jd(int(l1[18:20]), float(l1[20:32])),
                        float(l1[33:43]),
                        _tle_exp(l1[53:61]),
                        float(l2[8:16]), float(l2[17:25]), ecc,
                        float(l2[34:42]), float(l2[43:51]), n,
                    ))
                except ValueError:
                    continue
    df = pd.DataFrame(rows, columns=COLS)
    df["source_file"] = zip_path.name
    print(f"  {zip_path.name}: {n_pairs:,} TLE pairs scanned, "
          f"{len(df):,} kept  ({time.time() - t0:.0f}s)", flush=True)
    return df, n_pairs


def main():
    missing = [p for p in C.TLE_ZIPS if not p.exists()]
    if missing:
        sys.exit(f"Missing TLE zip(s): {missing}\nSet TLE_DIR or edit config.py")
    print(f"[1/5] Extracting LEO sample (NORAD % {C.SAMPLE_MOD} == 0) from "
          f"{len(C.TLE_ZIPS)} archives in parallel ...")
    with Pool(len(C.TLE_ZIPS)) as pool:
        results = pool.map(extract_one, [str(p) for p in C.TLE_ZIPS])
    df = pd.concat([r[0] for r in results], ignore_index=True)
    total_pairs = sum(r[1] for r in results)

    # ---- preprocessing: UTC timestamps, sort, exact-duplicate removal
    df["epoch"] = pd.to_datetime(df["epoch_jd"] - 2440587.5, unit="D", utc=True)
    n0 = len(df)
    df = df.drop_duplicates(subset=["norad", "epoch_jd"]).sort_values(
        ["norad", "epoch"]).reset_index(drop=True)
    df = df[(df["epoch"] >= "2023-01-01") & (df["epoch"] < "2026-01-01")]
    print(f"  total scanned: {total_pairs:,} | kept {n0:,} | "
          f"after dedupe/time filter: {len(df):,} rows, "
          f"{df['norad'].nunique():,} objects")
    df.to_pickle(C.TLE_SAMPLE_FILE)
    print(f"  saved -> {C.TLE_SAMPLE_FILE.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
