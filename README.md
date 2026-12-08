# Space-Weather-Driven Drag Anomalies — working model

Early detection of abnormal LEO orbital decay from **TLE histories (2023–2025)** and
**space-weather indices (Kp, ap, Dst, F10.7)**. This repository implements the
methodology from Report 1, plus the five-method comparison and the evaluation that
Submission 2 requires.

---------------------------------------------------------------------------------

## 1. Setup (one time)

```bash
cd "DATA MINING MODEL"
python3 -m pip install -r requirements.txt
```

The raw zips (`tle2023.txt.zip`, `tle2024.txt.zip`, `tle2025.txt.zip`) are read
**directly from the Desktop** (one folder above this project), and they never need
unzipping. If they're somewhere else, run `export TLE_DIR=/path/to/zips` first or
edit `config.py`.

The space-weather files (NASA OMNI2, `data/space_weather/omni2_YYYY.dat`) are
already downloaded. If they go missing, the code downloads them again.

## 2. Run

| Command | What it does | Time* |
|---|---|---|
| `python3 run_pipeline.py` | Full pipeline: EDA, 5 models, ablation, feature importance | ~5 min |
| `python3 run_pipeline.py --quick` | Models and results only (good for a live demo) | ~3 min |
| `python3 run_pipeline.py --extract` | Also re-streams the 8 GB of raw TLE zips | +1–2 min |
| `python3 demo.py` | Alert report for 10 May 2024, the day before the Gannon storm peak | 2 s |
| `python3 demo.py --date 2024-10-09` | Alert report for any date | 2 s |
| `python3 demo.py --norad 45400` | Plot of one satellite: decay, CUSUM, alerts | 2 s |

\*Measured on this Mac (12 cores, 16 GB RAM).

In **VS Code**, open this folder, pick a configuration in the **Run and Debug**
panel (`.vscode/launch.json` has all of the above), and press ▶.

Outputs:
* `outputs/figures/` holds the EDA (`eda_*.png`) and result (`results_*.png`) figures
* `outputs/tables/` holds `results_main.csv`, `results_ablation.csv`, `feature_importance.csv` and `eda_summary.csv`
* `outputs/run_log.txt` is the console log of the last full run

## 3. Project structure

```
config.py              all paths, thresholds, split dates, storm windows
run_pipeline.py        runs every step end-to-end
demo.py                alert report / per-satellite plot for the presentation
src/extract_tles.py    STEP 1  stream the zips, parse TLEs, LEO sample, dedupe
src/space_weather.py   STEP 2  OMNI2 hourly -> daily Kp/ap/Dst/F10.7
src/features.py        STEP 3  orbital features, quiet baseline, labels, CUSUM, coherence
src/eda.py             STEP 4  exploratory data analysis
src/models.py          STEP 5  DT, K-NN, NB, SVM + proposed SCC detector
src/evaluate.py        metrics, lead time, plots
```

## 4. Method (mapped to the report)

**Data (III-A).** 56.2 M TLE pairs are streamed. A deterministic object sample is
kept (NORAD id divisible by 20, about 5 % of the catalogue), restricted to LEO
(mean motion ≥ 11.25 rev/day, e < 0.05, altitude 250–1000 km) with at least 120
days of coverage. That leaves **1,163 objects, 1.71 M TLEs and 813,608
object-days**. Epochs are converted to UTC, records are sorted, and exact
duplicates are dropped. Gaps over 3 days are never bridged, and nothing is
interpolated.

**Features (III-B).**
* `a = (μ/n²)^(1/3)` and altitude. `da/dt` (m/day) is computed over the real elapsed time.
* Energy-dissipation rate `(dE/dt)/|E| = (da/dt)/a`.
* `ΔB*`: B* relative to its own trailing 7-day median.
* Space weather aligned by UTC day: Kp max, ap, Dst min, ΔDst (storm onset), 3-day cumulative ap, F10.7 and its 81-day mean.

**Quiet-time baseline (III-E).** For each object: the median and MAD of `da/dt`
over its **last 20 quiet (Kp < 3), non-maneuver days**, using only days strictly
before *t*. This gives the residual
`z = −(da/dt − baseline) / (1.4826·MAD)`, where positive means the object is
decaying faster than its own quiet norm.

**Labels (III-C).** Physics rules, documented in `src/features.py`:
* *maneuver*: `da/dt > +200 m/day`. Drag can only lower an orbit.
* *drag anomaly*: `z > 3`, with no maneuver on day t−1, t or t+1.

**Task.** **Next-day early warning.** Using only information available at the end
of day *t*, predict whether the object shows a drag anomaly on day *t+1*.

**Chronological split (V).**
* Train: Feb–Dec 2023, which includes the Q3-2023 quiet control.
* Validation: Jan–Apr 2024. Only the alarm threshold is tuned here.
* Test: **May 2024 – Dec 2025**, covering the Gannon storm, the Oct 2024 storm and the 2025 storms.

No random shuffling is used anywhere.

### The 5 methods
| # | Method | Features |
|---|---|---|
| 1 | Decision Tree (depth 8, balanced) | standard 9 features |
| 2 | K-Nearest Neighbours (k = 25, distance weighted) | standard 9 features |
| 3 | Gaussian Naive Bayes | standard 9 features |
| 4 | SVM with RBF kernel (Nyström approximation + linear SVM, balanced) | standard 9 features |
| 5 | **Proposed: SW-CUSUM-Coherence (SCC) detector** | standard + 12 evidence features |

**Proposed SCC detector (novelty, Section IV).** It combines:
1. an object-specific quiet-time decay baseline, which turns raw decay into a robust residual z-score;
2. one-sided **CUSUM** accumulation of residual evidence (k = 0.5, reset after maneuvers);
3. **cross-satellite coherence**: the fraction of *other* objects in the same 50 km altitude shell, and in the whole fleet, that are anomalous that day (leave-one-out). Storms hit many satellites at once; a maneuver affects only one;
4. lagged space-weather drivers;
5. gradient-boosted trees on this evidence vector, with the alarm threshold tuned on the later validation window.

The pure rule-based CUSUM detector from the report is also reported as an
unsupervised reference.

### Evaluation metrics
The 5 main metrics are **Accuracy, Precision, Recall, F1-score and ROC-AUC**.

Supporting metrics:
* false-alarm rate (FPR)
* MCC and PR-AUC
* recall inside the storm windows
* false-alarm rate on quiet test days
* event-level detection rate and lead time (alarm within the 48 h before an object's first anomaly in each storm window)

## 5. Results

These numbers come from the last full run (`outputs/run_log.txt`). The test set
is May 2024 – Dec 2025: 433,922 object-days, 3.96 % of them positive.

| Method | Accuracy | Precision | Recall | F1 | ROC-AUC | FAR | MCC | PR-AUC |
|---|---|---|---|---|---|---|---|---|
| Decision Tree | 0.908 | 0.207 | 0.473 | 0.288 | 0.835 | 0.075 | 0.271 | 0.193 |
| K-NN | 0.888 | 0.156 | 0.414 | 0.227 | 0.776 | 0.092 | 0.205 | 0.181 |
| Naive Bayes | 0.782 | 0.108 | 0.622 | 0.184 | 0.761 | 0.212 | 0.191 | 0.156 |
| SVM (RBF) | 0.828 | 0.129 | 0.586 | 0.212 | 0.800 | 0.163 | 0.215 | 0.135 |
| **Proposed SCC** | **0.967** | **0.588** | 0.557 | **0.572** | **0.929** | **0.016** | **0.555** | **0.595** |
| CUSUM rule (unsupervised ref.) | 0.797 | 0.114 | 0.612 | 0.193 | 0.746 | 0.195 | 0.199 | 0.192 |

Accuracy is inflated by class imbalance (96 % negatives), so judge the models on
F1, MCC and PR-AUC.

**Gannon storm demo** (`python3 demo.py --date 2024-05-10`). On 10 May 2024 the
detector raised alerts for 254 of 749 objects, and 201 of the 220 that could be
checked (91 %) had a drag anomaly the next day.

**Ablation** (`outputs/tables/results_ablation.csv`), F1 / PR-AUC:
* Full SCC: 0.572 / 0.595
* Without the quiet-time baseline: 0.394 / 0.339. This is the biggest contributor.
* Without space weather: 0.533 / 0.548
* Without coherence: 0.571 / 0.592. Negligible.
* Without CUSUM: 0.575 / 0.602. Negligible; slightly better without it.
* Gradient boosting on the baseline features only: 0.301. So the gain comes from the engineered evidence features, not from the classifier.
* Giving the SCC features to the baselines helps too: Decision Tree 0.288 → 0.524, K-NN 0.227 → 0.349.

**Lagged association.** Kp on day *t* correlates most strongly with the fleet
anomaly rate on day *t+1* (EDA), which matches the 1-day thermosphere/TLE response.

## 6. Limitations (be ready for these questions in the demo)
* The labels are **rule-based** (a residual z-score threshold), not independently verified events. The baseline and threshold choices shape them.
* The maneuver rule only catches orbit *raises*. Lowering burns, such as deorbits, can be mislabelled as drag anomalies.
* Daily resolution: the lead time is measured in days, not the 3–12 h the report aims for. TLE cadence (median 9.6 h) limits this.
* B* is a fit parameter, not a density measurement. Correlation with Kp is association, not proof of cause.
* SVM uses a Nyström RBF approximation so it can train on the full 180 k-row training set. An exact kernel SVC on 400 k test rows takes more than 10 minutes.

## 7. Report (IEEE A4, Submission 2)
* `report/Report2_DM_IEEE.docx` is the generated report.
* To rebuild it after rerunning the pipeline:

```bash
python3 -m src.report_figures
```
```bash
cd report && npm install docx && node build_report.js
```
