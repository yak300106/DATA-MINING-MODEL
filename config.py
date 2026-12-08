"""
Central configuration for the LEO drag-anomaly project.
Edit paths here if your TLE zip files live somewhere else.
"""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- data paths
# By default the raw TLE zips are expected one folder up (the Desktop).
# Override with:  export TLE_DIR=/path/to/zips
TLE_DIR = Path(os.environ.get("TLE_DIR", ROOT.parent))
TLE_ZIPS = [TLE_DIR / f"tle{y}.txt.zip" for y in (2023, 2024, 2025)]

DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
SW_DIR = DATA_DIR / "space_weather"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"
for d in (PROCESSED_DIR, SW_DIR, FIG_DIR, TABLE_DIR):
    d.mkdir(parents=True, exist_ok=True)

TLE_SAMPLE_FILE = PROCESSED_DIR / "tle_sample.pkl"
DAILY_FILE = PROCESSED_DIR / "daily_features.pkl"
SW_FILE = PROCESSED_DIR / "space_weather_daily.pkl"

# ------------------------------------------------------------ object filters
# Objects are sampled deterministically: keep NORAD IDs where id % SAMPLE_MOD == 0.
# 20 -> ~5 % of LEO catalogue (~1,000+ objects, ~2M TLEs). Lower = more data.
SAMPLE_MOD = 20
MIN_MEAN_MOTION = 11.25      # rev/day  -> LEO (period < 128 min)
MAX_ECC = 0.05               # near-circular orbits only
ALT_MIN_KM, ALT_MAX_KM = 250, 1000
MIN_DAYS_COVERAGE = 120      # object needs >= this many daily records

# ------------------------------------------------------- physical constants
MU_EARTH = 398600.4418       # km^3/s^2
R_EARTH = 6378.137           # km

# ------------------------------------------------------- method parameters
QUIET_KP_MAX = 3.0           # day counts as "quiet" if daily max Kp < 3
ANOMALY_Z = 3.0              # robust z-score defining a drag anomaly
MANEUVER_DA_M = 200.0        # +200 m/day rise in semi-major axis -> maneuver
CUSUM_K = 0.5                # CUSUM slack (in robust-sigma units)
CUSUM_H = 4.0                # CUSUM decision threshold
SHELL_WIDTH_KM = 50          # altitude shell width for cross-satellite coherence

# ------------------------------------------------- chronological split
TRAIN_END = "2023-12-31"     # train: 2023 (contains Q3-2023 quiet control)
VAL_END = "2024-04-30"       # validation: Jan-Apr 2024 (threshold tuning)
# test: May 2024 -> end of 2025 (Gannon storm May 2024, Oct 2024, 2025 storms)

STORM_WINDOWS = {
    "Gannon storm (May 2024)": ("2024-05-10", "2024-05-13"),
    "Oct 2024 storm": ("2024-10-10", "2024-10-12"),
    "Jun 2025 storm": ("2025-06-01", "2025-06-02"),
    "Nov 2025 storm": ("2025-11-12", "2025-11-13"),
}
QUIET_CONTROL = ("2023-07-01", "2023-09-30")

RANDOM_STATE = 42
