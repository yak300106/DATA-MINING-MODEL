"""
STEP 4 - Models: 4 classical baselines + the proposed method.

Task: next-day drag-anomaly early warning (binary), chronological split.

Baselines (taught in class) use the STANDARD feature set (raw orbital + raw
space-weather features, no object-specific normalisation):
    Decision Tree, K-Nearest Neighbours, Gaussian Naive Bayes, SVM (RBF)

Proposed method  -  SW-CUSUM-Coherence detector (SCC):
    1. object-specific quiet-time decay baseline -> robust residual z-score
    2. one-sided CUSUM accumulation of residual evidence
    3. cross-satellite altitude-shell coherence (leave-one-out)
    4. lagged space-weather drivers (Kp, Dst onset dDst, cumulative ap, F10.7_81)
    5. gradient-boosted decision trees on this evidence vector, with the alarm
       threshold tuned on a chronologically later validation window.

Also reported (for discussion): the pure rule-based CUSUM detector from the
report (alarm if CUSUM > h) - fully unsupervised, no training labels.
"""
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_approximation import Nystroem
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

import config as C

BASE_FEATURES = [
    "alt", "da_dt", "log_bstar", "dbstar", "dincl",
    "kp_max", "dst_min", "ap_mean", "f107",
]
NOVEL_FEATURES = [
    "z_decay", "z_decay_lag1", "z_decay_3d", "cusum",
    "shell_coh", "global_coh",
    "kp_max_lag1", "d_dst", "ap_3day", "f107_81", "base_med", "da_dt_lag1",
]
PROPOSED_FEATURES = BASE_FEATURES + NOVEL_FEATURES

KNN_TRAIN_ROWS = 40_000   # K-NN prediction cost grows with stored training rows


def _subsample(X, y, n, seed=C.RANDOM_STATE):
    if len(y) <= n:
        return X, y
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    n_pos = min(len(pos), n // 2)          # balance classes in the subsample
    idx = np.concatenate([rng.choice(pos, n_pos, replace=False),
                          rng.choice(neg, n - n_pos, replace=False)])
    return X[idx], y[idx]


class Model:
    """Uniform wrapper: fit / score (continuous) / predict with tuned threshold."""

    def __init__(self, name, estimator, features, subsample=None, kind="proba"):
        self.name, self.est, self.features = name, estimator, features
        self.subsample, self.kind = subsample, kind
        self.threshold = 0.5 if kind == "proba" else 0.0
        self.fit_seconds = 0.0

    def fit(self, df):
        X = df[self.features].to_numpy(dtype=float)
        y = df["target"].to_numpy(dtype=int)
        if self.subsample:
            X, y = _subsample(X, y, self.subsample)
        t = time.time()
        self.est.fit(X, y)
        self.fit_seconds = time.time() - t
        return self

    def score(self, df):
        X = df[self.features].to_numpy(dtype=float)
        if self.kind == "proba":
            return self.est.predict_proba(X)[:, 1]
        return self.est.decision_function(X)

    def tune_threshold(self, df):
        """Pick the threshold that maximises F1 on the validation window."""
        s = self.score(df)
        y = df["target"].to_numpy(dtype=int)
        cand = np.unique(np.quantile(s, np.linspace(0.50, 0.999, 300)))
        best, best_t = -1, self.threshold
        for t in cand:
            p = s >= t
            tp = np.sum(p & (y == 1))
            f1 = 2 * tp / (p.sum() + y.sum() + 1e-9)
            if f1 > best:
                best, best_t = f1, t
        self.threshold = best_t
        return best

    def predict(self, df):
        return (self.score(df) >= self.threshold).astype(int)


class CusumRule(Model):
    """Unsupervised CUSUM change-point rule from the report (no training)."""

    def __init__(self):
        super().__init__("CUSUM rule (unsupervised)", None, ["cusum"], kind="score")
        self.threshold = C.CUSUM_H

    def fit(self, df):
        return self

    def score(self, df):
        return df["cusum"].fillna(0).to_numpy()


def _imp_scale(est):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)


def build_models(feature_set="base"):
    """feature_set='base' -> baselines on standard features (main comparison)
       feature_set='full' -> baselines given the proposed evidence features (ablation)"""
    F = BASE_FEATURES if feature_set == "base" else PROPOSED_FEATURES
    sfx = "" if feature_set == "base" else " +SCC features"
    return [
        Model("Decision Tree" + sfx, make_pipeline(
            SimpleImputer(strategy="median"),
            DecisionTreeClassifier(max_depth=8, min_samples_leaf=50,
                                   class_weight="balanced", random_state=C.RANDOM_STATE)), F),
        Model("K-NN" + sfx, _imp_scale(KNeighborsClassifier(n_neighbors=25, weights="distance",
                                                             n_jobs=-1)),
              F, subsample=KNN_TRAIN_ROWS),
        Model("Naive Bayes" + sfx, _imp_scale(GaussianNB()), F),
        # RBF-kernel SVM. An exact SVC is O(n^2) to train and slow to score
        # 400k+ rows, so the RBF kernel is approximated with Nystroem
        # (300 landmark points) and a linear SVM is trained in that space.
        Model("SVM (RBF)" + sfx, _imp_scale(make_pipeline(
            Nystroem(kernel="rbf", gamma=1.0 / len(F), n_components=300,
                     random_state=C.RANDOM_STATE),
            LinearSVC(C=0.5, class_weight="balanced", max_iter=5000,
                      random_state=C.RANDOM_STATE))),
              F, kind="score"),
    ]


def build_proposed(features=None, name="Proposed: SCC detector"):
    return Model(name, HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100,
        l2_regularization=1.0, class_weight="balanced", early_stopping=True,
        validation_fraction=0.1, random_state=C.RANDOM_STATE),
        features or PROPOSED_FEATURES)
