// Builds the IEEE A4 two-column conference report (Report Submission 2).
// Usage:  node report/build_report.js   (needs the `docx` npm package)
// Figures are read from outputs/report_figures/ (python3 -m src.report_figures)

const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell,
  AlignmentType, WidthType, BorderStyle, SectionType, TabStopType, ShadingType,
  VerticalAlign, HeightRule,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const FIG = path.join(ROOT, "outputs", "report_figures");
const OUT = path.join(ROOT, "report", "Report2_DM_IEEE.docx");

// ---------------------------------------------------------------- layout (IEEE A4)
const PAGE_W = 11906, PAGE_H = 16838;
const M_TOP = 1077, M_BOT = 2438, M_LR = 812;          // 19 mm, 43 mm, 14.32 mm
const COL_GAP = 239;                                     // 4.22 mm
const COL_W = Math.floor((PAGE_W - 2 * M_LR - COL_GAP) / 2); // ~5021 DXA
const FONT = "Times New Roman";
const BODY = 20; // 10 pt

// ---------------------------------------------------------------- inline markup
// *italic*  **bold**  ^sup^  ~sub~
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|\^[^^]+\^|~[^~]+~)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), font: FONT, bold: true, ...base }));
    else if (t.startsWith("*")) out.push(new TextRun({ text: t.slice(1, -1), font: FONT, italics: true, ...base }));
    else if (t.startsWith("^")) out.push(new TextRun({ text: t.slice(1, -1), font: FONT, superScript: true, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), font: FONT, subScript: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, ...base }));
  return out;
}

const P = (text, opts = {}) => new Paragraph({
  children: runs(text, { size: opts.size || BODY }),
  alignment: opts.align || AlignmentType.JUSTIFIED,
  indent: opts.noIndent ? undefined : { firstLine: 202 },
  spacing: { before: 0, after: opts.after || 0, line: 228 },
});

let secNo = 0;
const ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI"];
const H1 = (text) => {
  const label = text === "References" || text === "Acknowledgment" ? text : `${ROMAN[secNo++]}. ${text}`;
  return new Paragraph({
    children: [new TextRun({ text: label, font: FONT, size: BODY, smallCaps: true })],
    alignment: AlignmentType.CENTER, keepNext: true,
    spacing: { before: 160, after: 80 },
  });
};
const H2 = (text) => new Paragraph({
  children: [new TextRun({ text, font: FONT, size: BODY, italics: true })],
  keepNext: true, spacing: { before: 100, after: 50 },
});

// Equation: centered expression, number flush right
const EQ = (expr, n) => new Paragraph({
  children: [new TextRun({ text: "\t", font: FONT }), ...runs(expr, { size: BODY, italics: false }),
    new TextRun({ text: `\t(${n})`, font: FONT, size: BODY })],
  tabStops: [{ type: TabStopType.CENTER, position: Math.floor(COL_W / 2) },
    { type: TabStopType.RIGHT, position: COL_W }],
  spacing: { before: 60, after: 60 },
});

// Bullet with hanging indent (manual, IEEE style)
const BUL = (text) => new Paragraph({
  children: [new TextRun({ text: "•\t", font: FONT, size: BODY }), ...runs(text, { size: BODY })],
  alignment: AlignmentType.JUSTIFIED,
  tabStops: [{ type: TabStopType.LEFT, position: 300 }],
  indent: { left: 300, hanging: 200 },
  spacing: { before: 0, after: 20, line: 228 },
});

// ---------------------------------------------------------------- figures
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
let figNo = 0;
function FIGURE(file, caption) {
  figNo++;
  const f = path.join(FIG, file);
  const { w, h } = pngSize(f);
  const width = 332; // px  (~3.46 in at 96 dpi)
  return [
    new Paragraph({
      children: [new ImageRun({ type: "png", data: fs.readFileSync(f),
        transformation: { width, height: Math.round(width * h / w) } })],
      alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 80, after: 40 },
    }),
    new Paragraph({
      children: runs(`Fig. ${figNo}.  ${caption}`, { size: 16 }),
      alignment: AlignmentType.JUSTIFIED, spacing: { before: 0, after: 120 },
    }),
  ];
}

// ---------------------------------------------------------------- tables
let tabNo = 0;
const thin = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
function TABLE(title, header, rows, widths, opts = {}) {
  tabNo++;
  const total = widths.reduce((a, b) => a + b, 0);
  const fs8 = opts.size || 15;
  const cell = (t, i, isHead, bold) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA },
    margins: { top: 20, bottom: 20, left: 50, right: 50 },
    verticalAlign: VerticalAlign.CENTER,
    borders: { top: isHead ? thin : none, bottom: isHead ? thin : none, left: none, right: none },
    shading: isHead ? { type: ShadingType.CLEAR, fill: "EDEDED", color: "auto" } : undefined,
    children: [new Paragraph({
      children: runs(String(t), { size: fs8, bold: isHead || bold }),
      alignment: i === 0 || opts.leftAll ? AlignmentType.LEFT : AlignmentType.CENTER,
    })],
  });
  const trs = [new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, i, true)) })];
  rows.forEach((r, ri) => {
    const bold = opts.boldRows && opts.boldRows.includes(ri);
    trs.push(new TableRow({ children: r.map((c, i) => cell(c, i, false, bold)) }));
  });
  // bottom rule
  const lastRow = trs[trs.length - 1];
  return [
    new Paragraph({ children: [new TextRun({ text: `TABLE ${ROMAN[tabNo - 1]}`, font: FONT, size: 16, smallCaps: true })],
      alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 0 } }),
    new Paragraph({ children: [new TextRun({ text: title, font: FONT, size: 16, smallCaps: true })],
      alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 0, after: 60 } }),
    new Table({
      width: { size: total, type: WidthType.DXA }, columnWidths: widths,
      alignment: AlignmentType.CENTER,
      borders: { top: thin, bottom: thin, left: none, right: none, insideHorizontal: none, insideVertical: none },
      rows: trs,
    }),
    new Paragraph({ children: [], spacing: { before: 0, after: 100 } }),
  ];
}

// ================================================================== CONTENT
const C = []; // two-column body

// ---- Abstract & keywords
C.push(new Paragraph({
  children: [new TextRun({ text: "Abstract", font: FONT, size: 18, bold: true, italics: true }),
    new TextRun({ text: "—Atmospheric drag is the largest source of orbit-prediction error for satellites in low Earth orbit (LEO), and it becomes far less predictable during geomagnetic storms, when the thermosphere heats and expands within hours. Empirical density models respond to such storms through smoothed space-weather indices, and high-precision tracking or accelerometer data are not available for most catalogued objects. This paper presents a public-data workflow that issues next-day warnings of abnormal LEO orbital decay using only Two-Line Element (TLE) histories and space-weather indices. From 56.2 million TLEs (2023–2025) a reproducible sample of 1,163 LEO objects (813,608 object-days) is built and aligned with NASA OMNI2 Kp, ap, Dst and F10.7. The proposed SW-CUSUM-Coherence (SCC) detector converts each object’s decay rate into a residual against its own quiet-time baseline, accumulates evidence with a one-sided CUSUM, measures cross-satellite coherence within altitude shells, and combines this evidence with lagged space-weather drivers in a gradient-boosted classifier. Under a strictly chronological split, with testing from May 2024 to December 2025 (including the May 2024 Gannon superstorm), SCC reached an F1-score of 0.572, ROC-AUC of 0.929 and a false-alarm rate of 1.6%, against a best F1 of 0.288 for the Decision Tree, K-Nearest Neighbour, Naive Bayes and SVM baselines. Ablation shows that the object-specific quiet-time baseline is the dominant contributor to this gain.", font: FONT, size: 18, bold: true })],
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 80 },
}));
C.push(new Paragraph({
  children: [new TextRun({ text: "Keywords", font: FONT, size: 18, bold: true, italics: true }),
    new TextRun({ text: "—low Earth orbit, atmospheric drag, space weather, two-line elements, anomaly detection, CUSUM, gradient boosting, data mining", font: FONT, size: 18, bold: true })],
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 120 },
}));

// ---- I. Introduction
C.push(H1("Introduction"));
C.push(H2("A. Background"));
C.push(P("Low Earth Orbit (LEO), commonly taken as altitudes of roughly 200–2,000 km, has become heavily congested as commercial constellations join government and scientific missions. Collision avoidance, conjunction screening and re-entry prediction all depend on accurate orbit propagation, and for LEO objects the dominant uncertainty in that propagation is atmospheric drag. Drag depends on thermospheric neutral density, which varies with solar extreme-ultraviolet irradiance and with geomagnetic energy input at high latitudes [1]. During coronal mass ejection and stream-interaction storms, Joule heating can raise density at a given altitude several-fold within hours, producing faster-than-predicted decay and large along-track errors [2]."));
C.push(P("The operational consequences are well documented. In February 2022 a modest geomagnetic storm led to the loss of 38 newly launched Starlink satellites that could not climb out of a denser-than-expected atmosphere [3]. Empirical density models such as NRLMSISE-00 [4] and JB2008 [5] are driven by proxies such as F10.7 and Kp/ap, which are averaged over hours to days and therefore capture the early storm response only partially."));
C.push(H2("B. Problem Statement"));
C.push(P("Public orbital information for the full catalogue is available only as TLEs, which are fitted mean-element snapshots intended for the SGP4 propagator [6] rather than direct measurements of density. This creates two practical challenges: (i) recognising unusually fast decay of a particular object early enough to be useful, and (ii) separating environmental drag from deliberate orbit changes, data-fitting artefacts and object-specific behaviour."));
C.push(H2("C. Objectives and Contributions"));
C.push(P("This work asks whether public TLE histories combined with standard space-weather indices can provide useful one-day-ahead warning of abnormal orbital decay for a general population of LEO objects. Its contributions are:"));
C.push(BUL("an auditable pipeline that streams multi-gigabyte raw TLE archives, derives interpretable decay features and aligns them with hourly OMNI2 indices;"));
C.push(BUL("a novel SW-CUSUM-Coherence (SCC) detector that combines an object-specific quiet-time baseline, CUSUM evidence accumulation, cross-satellite altitude-shell coherence and lagged space-weather drivers;"));
C.push(BUL("a chronological comparison of SCC with four classical data-mining methods (Decision Tree, K-NN, Naive Bayes and SVM) using five standard metrics, supported by storm-window analysis, ablation and permutation importance."));

// ---- II. Literature review
C.push(H1("Literature Review"));
C.push(P("Prior work falls into three groups, summarised in Table I."));
C.push(P("*Storm-time drag characterisation.* Oliveira *et al.* [7] analysed 523 Starlink re-entries between 2020 and 2024 and found that re-entry rates accelerated with geomagnetic activity. Parker and Linares [8] quantified drag anomalies of 96 non-maneuvering LEO satellites during the May 2024 Gannon storm, and Zhang *et al.* [9] linked energy input, thermospheric density and LEO orbital response for the same event. Ranjan *et al.* [10] reported evidence of thermospheric overcooling after the storm, which implies a post-storm density deficit. These studies are retrospective and do not provide an operational detector."));
C.push(P("*Density estimation and decay prediction.* SODA [11] predicts storm-induced decay with roughly 20 h lead time but requires geodetic-satellite densities and real-time solar-wind measurements. Wu *et al.* [12] proposed a quasi-real-time TLE-based decay assessment for storms but without change-point detection or maneuver handling. Machine-learning density models trained on precise orbit-derived density [13] or GRACE/GRACE-FO accelerometer data [14] improve density accuracy, but those inputs are unavailable for most catalogued objects."));
C.push(P("*TLE anomaly and maneuver detection.* Lemmens and Krag [15] established TLE-based maneuver detection for LEO satellites; Baudier *et al.* [16] classified maneuvers using a deep matrix profile; Shorten *et al.* [17] applied optimal-proposal particle filters to TLE data; Zhang *et al.* [18] detected TLE outliers and space events with a genetic algorithm; and Thammawichai and Luangwilai [19] used data-driven models for TLE-based orbit prediction. None of these integrates space-weather covariates or targets storm-driven drag."));
C.push(...TABLE("Summary of Related Work",
  ["Ref.", "Method / key finding", "Limitation"],
  [
    ["[7]", "523 Starlink re-entries; rates rise with geomagnetic activity", "Retrospective; no detector"],
    ["[8]", "Drag anomalies of 96 satellites, May 2024 storm", "Descriptive only"],
    ["[9]", "Energy input → density → LEO decay, May 2024", "Single event"],
    ["[10]", "Post-storm thermospheric overcooling", "Physics study; no alerts"],
    ["[11]", "SODA: ~20 h decay forecast from density + solar wind", "Needs non-TLE data"],
    ["[12]", "Quasi-real-time TLE decay factor in storms", "No change-point or maneuver handling"],
    ["[13]", "ML density from precise orbits; error 40–60% → ~20%", "Needs POD density"],
    ["[14]", "Interpretable ML density from GRACE/GRACE-FO", "Needs accelerometers"],
    ["[15], [16]", "TLE maneuver detection / classification", "No space-weather input"],
    ["[17], [18]", "Particle filter / GA anomaly detection on TLEs", "No drag-specific target"],
    ["[19]", "Data-driven TLE orbit prediction", "Not anomaly detection"],
  ], [560, 2700, 1760], { size: 14 }));
C.push(P("*Research gap.* No published workflow (a) learns an object-specific quiet-time decay baseline from TLEs alone, (b) accumulates residual evidence over time, (c) checks whether neighbouring satellites respond at the same time, and (d) evaluates one-day-ahead warning against classical data-mining baselines under a chronological split that includes the 2024–2025 solar-maximum storms. This work addresses that gap."));

// ---- III. Dataset
C.push(H1("Dataset Description"));
C.push(H2("A. Two-Line Element Archives"));
C.push(P("Three yearly TLE archives were used (tle2023, tle2024, tle2025), totalling 7.9 GB uncompressed and 56,194,580 TLE pairs (15.7 M, 19.7 M and 20.8 M respectively). Each record carries the NORAD catalogue number, epoch, mean motion *n*, its first derivative, the B* drag term, inclination, RAAN, eccentricity, argument of perigee and mean anomaly. Because every orbit is represented many times per day across the catalogue, a deterministic object sample was drawn: objects whose NORAD number is divisible by 20 (about 5% of the catalogue), restricted to LEO (*n* ≥ 11.25 rev/day), near-circular orbits (*e* < 0.05), altitudes of 250–1,000 km and at least 120 days of coverage."));
C.push(H2("B. Space-Weather Indices"));
C.push(P("Hourly NASA OMNI2 data [20] for 2023–2025 supplied the planetary Kp index [21], ap, the Dst ring-current index and the F10.7 solar radio flux. During the 1,096 study days Kp reached 9.0, Dst fell to −406 nT (11 May 2024) and F10.7 ranged from 112 to 413 sfu; 40.1% of days were quiet (daily maximum Kp < 3), 139 days reached Kp ≥ 5 and 26 days reached Kp ≥ 7. Table II summarises the final dataset."));
C.push(...TABLE("Dataset Summary",
  ["Quantity", "Value"],
  [
    ["TLE pairs scanned (2023–2025)", "56,194,580"],
    ["TLEs after sampling, dedupe, filters", "1,710,172"],
    ["LEO objects", "1,163"],
    ["Object-days (daily records)", "813,608"],
    ["Median altitude (10th–90th pct.)", "559 km (451–865 km)"],
    ["Median TLE interval / days per object", "9.6 h / 732 days"],
    ["Labelled object-days", "739,786"],
    ["Drag-anomaly days (positive rate)", "29,489 (3.99%)"],
    ["Maneuver days (objects)", "14,979 (541)"],
    ["Space-weather days (OMNI2)", "1,096"],
  ], [3100, 1920], { size: 15 }));

// ---- IV. Methodology
C.push(H1("Proposed Methodology"));
C.push(P("Fig. 1 shows the overall architecture. A data layer streams the TLE archives and space-weather files; a processing layer cleans the data, engineers orbital features and computes the evidence features; and a decision layer produces ranked next-day alerts together with the evidence behind each one."));
C.push(...FIGURE("fig1_architecture.png", "Architecture of the proposed SCC workflow."));
C.push(H2("A. Preprocessing"));
C.push(P("The archives are streamed directly from their zip containers and parsed with fixed-width field slicing, so the 7.9 GB of text is never unpacked to disk; the three years are processed in parallel. TLE epochs are converted to UTC, records are sorted by object and epoch, and exact duplicates (same object and epoch) are removed. TLEs are then aggregated to one record per object per UTC day using the median of each element, which suppresses fit-to-fit noise. Differences across gaps longer than three days are set to missing rather than bridged, and no gap filling or outlier deletion is applied, so the data remain auditable. After preprocessing only 2.3% of object-days lack a decay rate."));
C.push(H2("B. Feature Engineering"));
C.push(P("The semi-major axis follows from the mean motion *n* (in rad/s) and Earth’s gravitational parameter μ:"));
C.push(EQ("a = (μ / n^2^)^1/3^,   h = a − R~E~", 1));
C.push(P("The decay rate uses the true elapsed time between daily records, and the normalised energy-dissipation rate follows from the specific orbital energy *E* = −μ/2*a*:", { noIndent: true }));
C.push(EQ("ȧ = (a~t~ − a~t−1~) / Δt,    EDR = ė / |E| = ȧ / a", 2));
C.push(P("The drag term is compared with its own trailing seven-day median, ΔB* = (B*~t~ − med~7~B*) / |med~7~B*|, treating B* as an empirical fit parameter rather than a density measurement. The inclination change rate |Δ*i*|/Δ*t* captures plane changes. Space-weather features are the daily maximum Kp, mean ap, minimum Dst, F10.7 and their derived quantities: the previous-day Kp, the Dst change ΔDst (storm onset), 3-day cumulative ap (accumulated heating) and the 81-day mean F10.7.", { noIndent: true }));
C.push(H2("C. Object-Specific Quiet-Time Baseline"));
C.push(P("Decay rates differ by orders of magnitude between objects because of altitude and area-to-mass ratio, so a single global threshold is meaningless. For each object, the baseline median *m~t~* and median absolute deviation MAD~t~ of ȧ are computed over its last 20 *quiet* (Kp < 3), non-maneuver days strictly before day *t* (at least 8 required), and carried forward through active periods. The residual z-score is"));
C.push(EQ("z~t~ = −(ȧ~t~ − m~t~) / max(1.4826·MAD~t~, 15)", 3));
C.push(P("so that *z~t~* > 0 means the object is decaying faster than its own quiet-time norm; the 15 m/day floor reflects TLE fit noise.", { noIndent: true }));
C.push(H2("D. Labels and Prediction Target"));
C.push(P("Drag can only lower an orbit, so a day with ȧ > +200 m/day is labelled a *maneuver*. A day is labelled a *drag anomaly* when *z~t~* > 3 and no maneuver occurs on days *t*−1, *t* or *t*+1. The supervised target is early warning: using only information available at the end of day *t*, predict whether the object has a drag anomaly on day *t*+1. Pairs whose next record is not exactly one day later are excluded."));
C.push(H2("E. Proposed SCC Detector"));
C.push(P("SCC builds an evidence vector from three components in addition to the standard features. First, the residual of (3) and its lag and 3-day mean. Second, a one-sided CUSUM [22] accumulates persistent excess decay and is reset after maneuvers or gaps:"));
C.push(EQ("S~t~ = max(0, S~t−1~ + z~t~ − k),   k = 0.5", 4));
C.push(P("Third, cross-satellite coherence tests whether neighbours react at the same time, since a storm affects many objects in an altitude shell whereas a maneuver or mode change affects one. For object *j* in 50-km shell *s* on day *t*,", { noIndent: true }));
C.push(EQ("C~j,t~ = Σ~i∈s, i≠j~ 1[z~i,t~ > 2] / (N~s,t~ − 1)", 5));
C.push(P("is the leave-one-out fraction of other objects in the shell with elevated residuals; a fleet-wide version is also computed. The resulting 21-dimensional vector (9 standard and 12 evidence features) is classified with histogram-based gradient-boosted decision trees [23], [24], using balanced class weights and early stopping. The alarm threshold is chosen to maximise F1 on a validation window that lies strictly after the training data.", { noIndent: true }));
C.push(H2("F. Baseline Methods"));
C.push(P("Four classical methods were trained on the 9 standard features (altitude, ȧ, signed log B*, ΔB*, |Δ*i*|, Kp, Dst, ap and F10.7): a Decision Tree [25], K-Nearest Neighbours [26], Gaussian Naive Bayes, and a Support Vector Machine [27] with an RBF kernel. Because an exact kernel SVM scales quadratically with training size and is slow to score 434,000 test rows, the RBF kernel was approximated with the Nyström method [28] (300 landmarks) followed by a linear SVM trained on the full training set. Missing values were median-imputed and features standardised for K-NN, Naive Bayes and SVM. All thresholds were tuned on the same validation window as SCC. Table III lists the settings."));
C.push(...TABLE("Model Hyper-parameters",
  ["Method", "Settings"],
  [
    ["Decision Tree", "max depth 8; min leaf 50; balanced weights"],
    ["K-NN", "k = 25, distance-weighted; 40k balanced train subsample"],
    ["Naive Bayes", "Gaussian; standardised inputs"],
    ["SVM (RBF)", "Nyström 300 comp., γ = 1/d; linear SVM C = 0.5, balanced"],
    ["SCC (proposed)", "GBDT ≤400 iter., lr 0.05, 31 leaves, min leaf 100, L2 = 1, balanced"],
    ["SCC physics", "quiet Kp < 3; z > 3; maneuver +200 m/d; CUSUM k = 0.5, h = 4; shell 50 km"],
  ], [1250, 3770], { size: 14, leftAll: true }));

// ---- V. Evaluation metrics
C.push(H1("Evaluation Metrics"));
C.push(P("With TP, FP, TN and FN the confusion-matrix counts on the test set, the five primary metrics are accuracy, precision, recall, F1-score and the area under the ROC curve:"));
C.push(EQ("Acc = (TP + TN) / (TP + TN + FP + FN)", 6));
C.push(EQ("P = TP / (TP + FP),    R = TP / (TP + FN)", 7));
C.push(EQ("F1 = 2PR / (P + R)", 8));
C.push(P("ROC-AUC is the probability that a randomly chosen positive is scored above a randomly chosen negative, and is threshold-independent. Because only about 4% of object-days are positive, accuracy is dominated by the majority class; we therefore also report the false-alarm rate FAR = FP/(FP + TN), the Matthews correlation coefficient (MCC) [31] and the area under the precision–recall curve (PR-AUC), which is more informative than ROC under class imbalance [30]. Operational metrics include recall inside the four storm windows, FAR on quiet test days, and event-level detection: the share of objects with a storm-window anomaly that received an alarm within the preceding 48 h.", { noIndent: true }));

// ---- VI. Implementation
C.push(H1("Implementation Details"));
C.push(H2("A. Hardware and Software"));
C.push(P("All experiments ran on a laptop with an Intel Core i7-9750H (6 cores, 12 threads, 2.6 GHz), 16 GB RAM and macOS 15. The software stack was Python 3.13 with pandas 2.3, NumPy 2.3, scikit-learn 1.7 [29], SciPy 1.15 and Matplotlib 3.10. Extracting the sample from all three archives takes about 45 s using three parallel processes, feature engineering about 8 s, and the complete pipeline, including EDA, all models, ablation and permutation importance, about 5 min."));
C.push(H2("B. Experimental Protocol"));
C.push(P("Random splitting would leak storm days between training and testing, so the data were split chronologically: training from February to December 2023 (179,568 samples, 3.80% positive, including the Q3-2023 quiet control period), validation from January to April 2024 (81,678; 4.58%) used only to set alarm thresholds, and testing from May 2024 to December 2025 (433,922; 3.96%). The test period contains the Gannon storm (10–13 May 2024), the October 2024 storm and the June and November 2025 storms (Fig. 2). Further experiments were exploratory data analysis, an ablation of each SCC component, a test of the baselines with the SCC features, and permutation importance on 60,000 test samples."));
C.push(...FIGURE("fig2_timeseries.png", "Daily maximum Kp (red: Kp ≥ 6) and percentage of objects with a drag anomaly, 2023–2025. Dashed lines mark the train/validation/test boundaries; green shading marks the Q3-2023 quiet control."));

// ---- VII. Results
C.push(H1("Results and Discussion"));
C.push(H2("A. Exploratory Analysis"));
C.push(P("The labelled anomaly rate rises monotonically with geomagnetic activity, from 3.2% of object-days at Kp ≤ 3 to 6.2% at Kp 5–6 and 17.3% at Kp ≥ 7 (Fig. 3a). The Spearman correlation between daily Kp and the fleet anomaly rate peaks at a lag of one day (ρ = 0.288, against 0.272 at lag zero; Fig. 3b), consistent with the delayed thermospheric response and with TLE fits that only update after new tracking. At fleet level, the anomaly rate correlates most strongly with Dst (Pearson −0.50) and with 3-day cumulative ap (0.47), whereas F10.7 mainly controls the background decay rate (Spearman −0.41 with median ȧ). As Table IV shows, the Gannon and October 2024 storms each raised the share of anomalous objects to 15–19% and roughly tripled the median decay rate relative to the Q3-2023 quiet control. Storm-time decay was strongest in the lowest shells (Fig. 4)."));
C.push(...FIGURE("fig3_kp_relation.png", "(a) Share of anomalous object-days by daily maximum Kp. (b) Spearman correlation between Kp on day *t* and the fleet anomaly rate on day *t*+*L*."));
C.push(...TABLE("Storm Windows versus Quiet Control",
  ["Window", "Kp max", "Dst min", "Anom. %", "Med. ȧ"],
  [
    ["Q3 2023 (quiet)", "—", "—", "3.4", "−12.0"],
    ["Gannon, May 2024", "9.0", "−406", "19.1", "−40.2"],
    ["Oct 2024", "8.7", "−333", "15.3", "−41.4"],
    ["Jun 2025", "7.7", "−119", "4.5", "−11.3"],
    ["Nov 2025", "8.7", "−217", "17.7", "−16.7"],
  ], [1520, 760, 860, 900, 980], { size: 15 }));
C.push(...FIGURE("fig4_altitude.png", "Median decay rate by altitude band on quiet (Kp < 3) and storm (Kp ≥ 6) days."));

C.push(H2("B. Comparison of Methods"));
C.push(P("Table V reports the five primary metrics on the 433,922 test samples, and Table VI the supporting metrics. SCC achieved the best accuracy (0.967), precision (0.588), F1-score (0.572) and ROC-AUC (0.929), roughly doubling the F1-score of the best baseline (Decision Tree, 0.288) while issuing false alarms on only 1.6% of normal object-days, against 7.5–21.2% for the baselines. Its MCC (0.555) and PR-AUC (0.595) are about three times those of any baseline. Naive Bayes and SVM achieved higher recall (0.62 and 0.59) only by producing many more false alarms, which lowered their precision to 0.11–0.13. The ROC and precision–recall curves in Fig. 5 show that SCC dominates at practically every operating point. The unsupervised CUSUM rule alone (alarm when *S~t~* > 4) reached an F1 of 0.193, showing that persistence of excess decay carries information but is not sufficient on its own."));
C.push(...TABLE("Primary Metrics on the Test Set (May 2024–Dec 2025)",
  ["Method", "Acc.", "Prec.", "Rec.", "F1", "AUC"],
  [
    ["Decision Tree", "0.908", "0.207", "0.473", "0.288", "0.835"],
    ["K-NN", "0.888", "0.156", "0.414", "0.227", "0.776"],
    ["Naive Bayes", "0.782", "0.108", "**0.622**", "0.184", "0.761"],
    ["SVM (RBF)", "0.828", "0.129", "0.586", "0.212", "0.800"],
    ["**SCC (proposed)**", "**0.967**", "**0.588**", "0.557", "**0.572**", "**0.929**"],
  ], [1520, 700, 700, 700, 700, 700], { size: 15 }));
C.push(...TABLE("Supporting and Operational Metrics",
  ["Method", "FAR", "MCC", "PR-AUC", "Storm rec.", "Quiet FAR"],
  [
    ["Decision Tree", "0.075", "0.271", "0.193", "0.323", "0.051"],
    ["K-NN", "0.092", "0.205", "0.181", "0.418", "0.069"],
    ["Naive Bayes", "0.212", "0.191", "0.156", "**0.895**", "0.063"],
    ["SVM (RBF)", "0.163", "0.215", "0.135", "0.851", "0.143"],
    ["**SCC (proposed)**", "**0.016**", "**0.555**", "**0.595**", "0.551", "**0.012**"],
    ["CUSUM rule", "0.195", "0.199", "0.192", "0.643", "0.202"],
  ], [1420, 680, 680, 760, 760, 720], { size: 15 }));
C.push(...FIGURE("fig5_roc_pr.png", "(a) ROC and (b) precision–recall curves of the five methods on the test set."));

C.push(H2("C. Storm Case Study"));
C.push(P("Fig. 6 follows the fleet through the Gannon storm. On 11 May 2024, when Dst reached −406 nT, 39% of monitored objects showed a drag anomaly. On the previous evening (10 May, Kp 8.7) SCC raised alarms for 254 of the 749 objects observed; of the 220 that could be verified the next day, 201 (91%) did experience a drag anomaly. Within storm windows SCC recalled 55% of anomalous object-days. Naive Bayes and SVM recalled more (0.90 and 0.85) because they effectively alarm on high Kp alone, but this behaviour also produced 6–14% false alarms on quiet days, against 1.2% for SCC. The detector also correctly reduced its alarm rate after the storm, when the object-specific residuals returned to normal despite continued elevated Kp."));
C.push(...FIGURE("fig6_gannon.png", "Gannon storm, May 2024: Kp and Dst (top); share of objects with a drag anomaly and share warned by SCC on the previous day (bottom)."));

C.push(H2("D. Ablation and Feature Importance"));
C.push(P("Table VII removes one evidence component at a time. Removing the quiet-time baseline features causes by far the largest loss (F1 0.572 → 0.394; PR-AUC 0.595 → 0.339), and removing space-weather inputs reduces F1 to 0.533. The same gradient-boosting model trained on the baseline features alone reaches only 0.301, which shows that the improvement comes from the engineered evidence rather than from the choice of classifier. Conversely, giving the SCC features to the Decision Tree raises its F1 from 0.288 to 0.524. By contrast, removing the CUSUM or coherence features changed F1 by less than 0.005: once the residual, its lag and its 3-day mean are available, the boosted trees already capture most of the persistence and fleet-wide information those features encode. Permutation importance (Fig. 7) agrees, ranking the residual z-score, altitude, the 3-day residual mean and the baseline level highest; among space-weather inputs, the storm-onset signal ΔDst is the most important."));
C.push(...TABLE("Ablation of the SCC Detector (Test Set)",
  ["Configuration", "F1", "AUC", "PR-AUC"],
  [
    ["SCC, all features", "0.572", "0.929", "0.595"],
    ["− CUSUM", "0.575", "0.931", "0.602"],
    ["− shell / fleet coherence", "0.571", "0.928", "0.592"],
    ["− quiet-time baseline", "0.394", "0.881", "0.339"],
    ["− space-weather inputs", "0.533", "0.917", "0.548"],
    ["GBDT, baseline features only", "0.301", "0.863", "0.264"],
    ["Decision Tree + SCC features", "0.524", "0.861", "0.463"],
    ["K-NN + SCC features", "0.349", "0.836", "0.359"],
  ], [2420, 860, 860, 880], { size: 15 }));
C.push(...FIGURE("fig7_importance.png", "Permutation importance of the 12 most important SCC features (purple: proposed evidence features; blue: standard features)."));

C.push(H2("E. Limitations"));
C.push(P("The labels are derived from a residual threshold rather than from independently verified events, so their quality depends on the baseline definition. The maneuver rule detects only orbit-raising burns, so lowering or de-orbit burns may be counted as drag anomalies. The daily resolution limits lead time to about one day, coarser than the hour-scale lead time that dense tracking could support. B* is a fitting parameter, and associations with space-weather indices indicate correlation, not causation. Finally, the RBF-SVM baseline uses a Nyström approximation rather than an exact kernel solution."));

// ---- VIII. Conclusion
C.push(H1("Conclusion and Future Work"));
C.push(P("This paper presented a public-data pipeline and the SW-CUSUM-Coherence detector for next-day warning of abnormal LEO orbital decay from TLEs and space-weather indices. On a chronological test spanning the 2024–2025 solar-maximum storms, SCC achieved an F1-score of 0.572, ROC-AUC of 0.929 and a false-alarm rate of 1.6%, clearly outperforming Decision Tree, K-NN, Naive Bayes and SVM baselines, and it correctly anticipated 91% of verifiable alarms on the eve of the Gannon peak. The main lesson is that normalising each object’s decay against its own quiet-time behaviour matters more than the choice of classifier. Future work will validate labels against published maneuver records and conjunction-screening data, add an explicit lowering-maneuver detector, move to sub-daily resolution using raw TLE intervals, and test whether coherence features add value at higher temporal resolution or for sparsely tracked objects."));

// ---- References
const REFS = [
  "J. T. Emmert, “Thermospheric mass density: A review,” *Adv. Space Res.*, vol. 56, no. 5, pp. 773–824, Sep. 2015, doi: 10.1016/j.asr.2015.05.038.",
  "D. M. Oliveira and E. Zesta, “Satellite orbital drag during magnetic storms,” *Space Weather*, vol. 17, no. 11, pp. 1510–1533, Nov. 2019, doi: 10.1029/2019SW002287.",
  "T.-W. Fang *et al.*, “Space weather environment during the SpaceX Starlink satellite loss in February 2022,” *Space Weather*, vol. 20, no. 11, Art. no. e2022SW003193, Nov. 2022, doi: 10.1029/2022SW003193.",
  "J. M. Picone, A. E. Hedin, D. P. Drob, and A. C. Aikin, “NRLMSISE-00 empirical model of the atmosphere: Statistical comparisons and scientific issues,” *J. Geophys. Res. Space Phys.*, vol. 107, no. A12, Dec. 2002, doi: 10.1029/2002JA009430.",
  "B. Bowman, W. K. Tobiska, F. Marcos, C. Huang, C. Lin, and W. Burke, “A new empirical thermospheric density model JB2008 using new solar and geomagnetic indices,” in *Proc. AIAA/AAS Astrodynamics Specialist Conf.*, Honolulu, HI, USA, Aug. 2008, doi: 10.2514/6.2008-6438.",
  "D. Vallado, P. Crawford, R. Hujsak, and T. S. Kelso, “Revisiting Spacetrack Report #3,” in *Proc. AIAA/AAS Astrodynamics Specialist Conf.*, Keystone, CO, USA, Aug. 2006, doi: 10.2514/6.2006-6753.",
  "D. M. Oliveira, E. Zesta, and K. Garcia-Sage, “Tracking reentries of Starlink satellites during the rising phase of solar cycle 25,” *Front. Astron. Space Sci.*, vol. 12, Art. no. 1572313, 2025, doi: 10.3389/fspas.2025.1572313.",
  "W. E. Parker and R. Linares, “Satellite drag analysis during the May 2024 Gannon geomagnetic storm,” *J. Spacecraft Rockets*, vol. 61, no. 5, pp. 1412–1416, Sep. 2024, doi: 10.2514/1.A36164.",
  "K. Zhang, Y. Huang, L. Lü, Q. Hao, P. Zuo, and F. Wei, “From energy input to orbital decay: Thermospheric density and LEO satellite response to the May 2024 Gannon geomagnetic storm,” *Atmosphere*, vol. 17, no. 11, Art. no. 1070, Oct. 2026, doi: 10.3390/atmos17111070.",
  "A. K. Ranjan, D. Nailwal, M. V. S. Krishna, A. Kumar, and S. Sarkhel, “Evidence of potential thermospheric overcooling during the May 2024 geomagnetic superstorm,” *J. Geophys. Res. Space Phys.*, vol. 129, no. 12, Art. no. e2024JA033148, Dec. 2024, doi: 10.1029/2024JA033148.",
  "S. Krauss, L. Drescher, M. Temmer, B. Suesser-Rechberger, A. Strasser, and S. Kroisz, “SODA – A tool to predict storm-induced orbit decays for low Earth-orbiting satellites,” *J. Space Weather Space Clim.*, vol. 14, Art. no. 23, 2024, doi: 10.1051/swsc/2024022.",
  "Y. Wu, D. Mao, T. Mao, Z. Chen, and J.-S. Wang, “A space weather approach for quasi-real-time assessment of satellite orbital decay during geomagnetic storms based on two-line element sets,” *Space Weather*, vol. 23, no. 3, Art. no. e2024SW004289, Mar. 2025, doi: 10.1029/2024SW004289.",
  "G. Acciarini *et al.*, “Improving thermospheric density predictions in low-Earth orbit with machine learning,” *Space Weather*, vol. 22, no. 2, Art. no. e2023SW003652, Feb. 2024, doi: 10.1029/2023SW003652.",
  "Q. Pan *et al.*, “Interpretable machine learning for thermospheric mass density modeling using GRACE/GRACE-FO satellite data,” *Space Weather*, vol. 23, no. 3, Art. no. e2024SW004259, Mar. 2025, doi: 10.1029/2024SW004259.",
  "S. Lemmens and H. Krag, “Two-line-elements-based maneuver detection methods for satellites in low Earth orbit,” *J. Guid. Control Dyn.*, vol. 37, no. 3, pp. 860–868, May 2014, doi: 10.2514/1.61300.",
  "S. Baudier, S. Velasco-Forero, F. Jean, D. Brooks, and J. Angulo, “Deep matrix profile for maneuver classification in low Earth orbit satellite trajectories,” in *Proc. 32nd Eur. Signal Process. Conf. (EUSIPCO)*, Lyon, France, Aug. 2024, pp. 1781–1785, doi: 10.23919/EUSIPCO63174.2024.10715206.",
  "D. P. Shorten, M. Humphries, J. Maclean, Y. Yang, and M. Roughan, “Optimal proposal particle filters for detecting anomalies and manoeuvres from two line element data,” *Acta Astronaut.*, vol. 228, pp. 709–723, Mar. 2025, doi: 10.1016/j.actaastro.2024.11.033.",
  "H. Zhang, C. Zhao, and Z. He, “Two-line element outlier and space event detection method based on multi-strategy genetic algorithm,” *Appl. Sci.*, vol. 14, no. 9, Art. no. 3729, Apr. 2024, doi: 10.3390/app14093729.",
  "M. Thammawichai and T. Luangwilai, “Data-driven satellite orbit prediction using two-line elements,” *Astron. Comput.*, vol. 46, Art. no. 100782, Jan. 2024, doi: 10.1016/j.ascom.2023.100782.",
  "J. H. King and N. E. Papitashvili, “Solar wind spatial scales in and comparisons of hourly Wind and ACE plasma and magnetic field data,” *J. Geophys. Res. Space Phys.*, vol. 110, no. A2, Feb. 2005, doi: 10.1029/2004JA010649.",
  "J. Matzka, C. Stolle, Y. Yamazaki, O. Bronkalla, and A. Morschhauser, “The geomagnetic Kp index and derived indices of geomagnetic activity,” *Space Weather*, vol. 19, no. 5, Art. no. e2020SW002641, May 2021, doi: 10.1029/2020SW002641.",
  "E. S. Page, “Continuous inspection schemes,” *Biometrika*, vol. 41, no. 1–2, pp. 100–115, 1954, doi: 10.1093/biomet/41.1-2.100.",
  "J. H. Friedman, “Greedy function approximation: A gradient boosting machine,” *Ann. Statist.*, vol. 29, no. 5, pp. 1189–1232, Oct. 2001, doi: 10.1214/aos/1013203451.",
  "G. Ke *et al.*, “LightGBM: A highly efficient gradient boosting decision tree,” in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 30, 2017, pp. 3146–3154.",
  "J. R. Quinlan, “Induction of decision trees,” *Mach. Learn.*, vol. 1, no. 1, pp. 81–106, Mar. 1986, doi: 10.1007/BF00116251.",
  "T. Cover and P. Hart, “Nearest neighbor pattern classification,” *IEEE Trans. Inf. Theory*, vol. 13, no. 1, pp. 21–27, Jan. 1967, doi: 10.1109/TIT.1967.1053964.",
  "C. Cortes and V. Vapnik, “Support-vector networks,” *Mach. Learn.*, vol. 20, no. 3, pp. 273–297, Sep. 1995, doi: 10.1007/BF00994018.",
  "C. K. I. Williams and M. Seeger, “Using the Nyström method to speed up kernel machines,” in *Proc. Adv. Neural Inf. Process. Syst. (NIPS)*, vol. 13, 2001, pp. 682–688.",
  "F. Pedregosa *et al.*, “Scikit-learn: Machine learning in Python,” *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.",
  "T. Saito and M. Rehmsmeier, “The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets,” *PLoS ONE*, vol. 10, no. 3, Art. no. e0118432, Mar. 2015, doi: 10.1371/journal.pone.0118432.",
  "D. Chicco and G. Jurman, “The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation,” *BMC Genomics*, vol. 21, Art. no. 6, Jan. 2020, doi: 10.1186/s12864-019-6413-7.",
];
C.push(H1("References"));
REFS.forEach((r, i) => C.push(new Paragraph({
  children: [new TextRun({ text: `[${i + 1}]\t`, font: FONT, size: 16 }), ...runs(r, { size: 16 })],
  alignment: AlignmentType.JUSTIFIED,
  tabStops: [{ type: TabStopType.LEFT, position: 400 }],
  indent: { left: 400, hanging: 400 },
  spacing: { before: 0, after: 30 },
})));

// ================================================================== TITLE BLOCK
const authors = [
  ["Ananya Kadam", "2024A7PS0341U", "Computer Science"],
  ["Kushagra Agrawal", "2024ACPS0280U", "Electronics & Computer Engineering"],
  ["Mahil Anandhi", "2023AAPS0907U", "Electronics and Communication"],
  ["Adiba Patel", "2025PHXP0003U", "Biotechnology"],
];
const fullW = PAGE_W - 2 * M_LR;
const aw = Math.floor(fullW / 4);
const authorTable = new Table({
  width: { size: aw * 4, type: WidthType.DXA }, columnWidths: [aw, aw, aw, aw],
  borders: { top: none, bottom: none, left: none, right: none, insideHorizontal: none, insideVertical: none },
  rows: [new TableRow({ children: authors.map(([n, id, dep]) => new TableCell({
    width: { size: aw, type: WidthType.DXA },
    borders: { top: none, bottom: none, left: none, right: none },
    children: [
      new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: n, font: FONT, size: 22 })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: id, font: FONT, size: 18 })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: dep, font: FONT, size: 18, italics: true })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "BITS Pilani Dubai Campus", font: FONT, size: 18 })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Dubai, UAE", font: FONT, size: 18 })] }),
    ],
  })) })],
});

const titleBlock = [
  new Paragraph({
    children: [new TextRun({ text: "Space-Weather-Driven Drag Anomalies: Early Detection of Abnormal Low Earth Orbit Decay from Two-Line Element Histories and Space-Weather Indices", font: FONT, size: 48 })],
    alignment: AlignmentType.CENTER, spacing: { before: 0, after: 240 },
  }),
  authorTable,
  new Paragraph({ children: [], spacing: { after: 160 } }),
];

const pageProps = {
  page: { size: { width: PAGE_W, height: PAGE_H },
    margin: { top: M_TOP, bottom: M_BOT, left: M_LR, right: M_LR } },
};

const doc = new Document({
  creator: "Kadam, Agrawal, Anandhi, Patel",
  title: "Space-Weather-Driven Drag Anomalies",
  styles: { default: { document: { run: { font: FONT, size: BODY } } } },
  sections: [
    { properties: { ...pageProps }, children: titleBlock },
    { properties: { ...pageProps, type: SectionType.CONTINUOUS, column: { count: 2, space: COL_GAP, equalWidth: true } },
      children: C },
  ],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(OUT, buf);
  console.log("wrote", OUT, `(${figNo} figures, ${tabNo} tables, ${REFS.length} references)`);
});
