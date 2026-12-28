"""Evaluation that is hard to fool: chance baselines, permutation tests, grouping."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC


def models(seed: int = 0) -> dict:
    """Candidate models. Imputing, scaling and tuning are refitted inside every fold.

    Settings are fixed and deliberately conservative for about 60 pages per class. Only
    ``logistic_tuned`` searches, and it does so inside the training part of each fold.
    """

    def scaled(*steps):
        return make_pipeline(SimpleImputer(strategy="median"), RobustScaler(), *steps)

    return {
        "logistic": scaled(LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000)),
        "logistic_tuned": GridSearchCV(
            scaled(SelectKBest(f_classif), LogisticRegression(class_weight="balanced")),
            {"selectkbest__k": [3, "all"], "logisticregression__C": [0.03, 0.3, 3.0]},
            scoring="balanced_accuracy",
            cv=3,
        ),
        "svm": scaled(SVC(C=1.0, class_weight="balanced")),
        "forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                100, min_samples_leaf=4, class_weight="balanced", random_state=seed, n_jobs=1
            ),
        ),
        "boosting": HistGradientBoostingClassifier(
            max_iter=40,
            max_leaf_nodes=7,
            min_samples_leaf=15,
            class_weight="balanced",
            random_state=seed,
        ),
    }


@dataclass(frozen=True)
class Result:
    model: str
    n: int
    balanced_accuracy: float
    chance: float
    null_95: float  # 95th percentile of scores under shuffled labels
    p_value: float

    @property
    def signal(self) -> bool:
        return self.p_value < 0.05

    def as_dict(self) -> dict:
        return {**asdict(self), "signal": self.signal}


def cv_score(model, x, y, groups, folds: int = 5, repeats: int = 1) -> float:
    """Balanced accuracy of out-of-fold predictions, averaged over repeats."""
    scores = []
    for seed in range(repeats):
        predicted = np.empty_like(y)
        splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        for train, test in splitter.split(x, y, groups):
            predicted[test] = model.fit(x[train], y[train]).predict(x[test])
        scores.append(balanced_accuracy_score(y, predicted))
    return float(np.mean(scores))


def _shuffle(y, groups, rng) -> np.ndarray:
    """Shuffle labels, moving whole groups when each group has one label."""
    names, index = np.unique(groups, return_inverse=True)
    if len(names) == len(y):
        return rng.permutation(y)
    first = np.array([y[index == i][0] for i in range(len(names))])
    if np.array_equal(first[index], y):
        return rng.permutation(first)[index]
    out = y.copy()  # labels vary inside groups: shuffle within each
    for i in range(len(names)):
        out[index == i] = rng.permutation(y[index == i])
    return out


def evaluate(
    x, y, groups=None, model: str = "logistic", permutations: int = 200, repeats: int = 3
) -> Result:
    """Cross-validate, then ask how often shuffled labels do at least as well."""
    x, y = np.asarray(x, float), np.asarray(y)
    groups = np.arange(len(y)) if groups is None else np.asarray(groups)
    estimator = models()[model]
    observed = cv_score(estimator, x, y, groups, repeats=repeats)
    rng = np.random.default_rng(0)
    null = np.array(
        [
            cv_score(estimator, x, _shuffle(y, groups, rng), groups, repeats=repeats)
            for _ in range(permutations)
        ]
    )
    return Result(
        model=model,
        n=len(y),
        balanced_accuracy=observed,
        chance=1 / len(np.unique(y)),
        null_95=float(np.percentile(null, 95)),
        p_value=float((1 + (null >= observed).sum()) / (1 + permutations)),
    )


def holm(p_values: dict) -> dict:
    """Holm-adjusted p-values, which allow for having run several tests."""
    ordered = sorted(p_values, key=p_values.get)
    adjusted, running = {}, 0.0
    for i, key in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - i) * p_values[key]))
        adjusted[key] = running
    return adjusted


def detection_limit(
    x, classes: int = 4, effects=(0.25, 0.5, 0.75, 1.0), trials: int = 40, null_trials: int = 200
) -> dict[str, float]:
    """How large a difference between classes this dataset could reveal.

    Labels are random. One feature of one class is shifted by ``effect`` robust standard
    deviations, and the result is the share of trials that beat 95% of unshifted ones.
    """
    x = np.asarray(x, float)
    spread = np.subtract(*np.nanpercentile(x, [75, 25], axis=0)) / 1.349
    rng = np.random.default_rng(0)
    base = np.arange(len(x)) % classes
    groups = np.arange(len(x))
    model = models()["logistic"]

    def score(effect: float) -> float:
        y = rng.permutation(base)
        shifted = x.copy()
        column = rng.integers(x.shape[1])
        shifted[y == 0, column] += effect * spread[column]
        return cv_score(model, shifted, y, groups)

    limit = np.percentile([score(0.0) for _ in range(null_trials)], 95)
    return {str(e): float(np.mean([score(e) > limit for _ in range(trials)])) for e in effects}


def agreement(a, b) -> dict[str, float]:
    """How far two sets of labels for the same items agree beyond chance."""
    a, b = np.asarray(a), np.asarray(b)
    return {
        "n": len(a),
        "raw": float(np.mean(a == b)),
        "kappa": float(cohen_kappa_score(a, b)),
    }
