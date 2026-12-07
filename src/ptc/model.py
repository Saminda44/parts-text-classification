"""Text classifier trained on weak labels, plus evaluation and a review queue.

Features: word 1-2 grams and character 2-4 grams of the description (character grams
tolerate abbreviations and typos), plus the catalogue section as a token, since the
section often decides the type (a COVER in CRANKCASE COVER is an engine part).

The classifier is trained only on parts the label model labelled with reasonable
confidence, and is then applied to *every* part, including those no rule fired on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import OneHotEncoder

from ptc.data import TYPES


class PartTypeModel:
    def __init__(self, use_section: bool = True, C: float = 4.0) -> None:
        self.use_section = use_section
        self.words = TfidfVectorizer(
            ngram_range=(1, 2), token_pattern=r"[A-Z0-9\-]+", lowercase=False
        )
        self.chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=False)
        self.section = OneHotEncoder(handle_unknown="ignore")
        self.clf = LogisticRegression(C=C, max_iter=2000)

    def _x(self, df: pd.DataFrame, fit: bool):
        d = df["Material_description"]
        parts = [
            self.words.fit_transform(d) if fit else self.words.transform(d),
            self.chars.fit_transform(d) if fit else self.chars.transform(d),
        ]
        if self.use_section:
            s = df[["section"]]
            parts.append(self.section.fit_transform(s) if fit else self.section.transform(s))
        return hstack(parts).tocsr()

    def fit(
        self, df: pd.DataFrame, labels: np.ndarray, weights: np.ndarray | None = None
    ) -> PartTypeModel:
        self.clf.fit(self._x(df, fit=True), labels, sample_weight=weights)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        proba = np.zeros((len(df), len(TYPES)))
        proba[:, self.clf.classes_] = self.clf.predict_proba(self._x(df, fit=False))
        return proba


def scores(truth: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Abstentions (-1) count as wrong, so coverage gaps are penalised, not hidden."""
    covered = pred >= 0
    return {
        "coverage": round(float(covered.mean()), 3),
        "accuracy": round(float((pred == truth).mean()), 3),
        "macro_f1": round(
            float(
                f1_score(truth, pred, labels=range(len(TYPES)), average="macro", zero_division=0)
            ),
            3,
        ),
    }


def per_class(truth: np.ndarray, pred: np.ndarray) -> pd.DataFrame:
    f1 = f1_score(truth, pred, labels=range(len(TYPES)), average=None, zero_division=0)
    cm = confusion_matrix(truth, pred, labels=range(len(TYPES)))
    rec = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    prec = np.diag(cm) / np.maximum(cm.sum(axis=0), 1)
    return pd.DataFrame(
        {"type": TYPES, "precision": prec.round(3), "recall": rec.round(3), "f1": f1.round(3)}
    )


def expected_calibration_error(proba: np.ndarray, truth: np.ndarray, bins: int = 10) -> float:
    conf = proba.max(axis=1)
    correct = proba.argmax(axis=1) == truth
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return round(float(ece), 4)


def review_threshold(proba: np.ndarray, truth: np.ndarray, target: float = 0.95) -> float:
    """Lowest confidence threshold whose auto-accepted predictions reach ``target`` accuracy.

    Candidates are quantiles of the confidence, not a fixed grid: confidences bunch near 1,
    so a grid in steps of 0.01 can jump straight past every useful threshold."""
    conf, correct = proba.max(axis=1), proba.argmax(axis=1) == truth
    for th in np.unique(np.quantile(conf, np.linspace(0, 0.95, 96))):
        m = conf >= th
        if m.sum() >= 20 and correct[m].mean() >= target:
            return float(th)
    return 1.0
