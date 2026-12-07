"""Weak supervision: keyword rules as noisy labellers, combined by a label model.

Each labelling function (LF) looks at one part and either votes for a type or abstains.
They are the kind of rules a planner writes in Excel: quick, mostly right, sometimes
wrong (every COVER is not cosmetic), and silent on anything they don't recognise.

Two ways to combine the votes:

* **majority vote**: most votes wins; ties and no-votes abstain,
* **label model** (one-coin Dawid-Skene): learns each rule's accuracy from how often it
  agrees with the others, with no labels at all, and weighs the votes accordingly. Rules
  that are often contradicted count for less.

  A rule's accuracy can only be learned where it overlaps with other rules. The crash
  rule here fires on 897 parts and never alongside another rule, so its accuracy is not
  identifiable: plain EM reasons in a circle (lower accuracy -> smaller class -> lower
  accuracy) and drove it to zero on the first run, deleting the whole class. So a rule
  with fewer than ``MIN_OVERLAP`` co-firings keeps the prior accuracy (0.75) instead of
  an estimate; the others get a MAP estimate under a Beta(4, 2) prior, floored at 0.5
  (better than chance), and class frequencies are smoothed towards uniform.

Neither is the final classifier. The label model's output becomes training labels for a
text classifier (``model.py``), which also covers the parts no rule fires on.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np
import pandas as pd

from ptc.data import TYPES

ABSTAIN = -1
MIN_OVERLAP = 30
K = len(TYPES)
T = {t: i for i, t in enumerate(TYPES)}


def _kw(words: list[str], label: str) -> Callable[[str, str], int]:
    pattern = re.compile(r"\b(" + "|".join(words) + r")\b")
    return lambda desc, sec: T[label] if pattern.search(desc) else ABSTAIN


def _section(sections: set[str], label: str) -> Callable[[str, str], int]:
    return lambda desc, sec: T[label] if sec in sections else ABSTAIN


LFS: dict[str, Callable[[str, str], int]] = {
    "service words": _kw(["FILTER", "FLTR", "ELEMENT", "PLUG", "SPARK", "OIL"], "service"),
    "wear words": _kw(
        ["PAD", "SHOE", "CHAIN", "SPROCKET", "SPRKT", "FRICTION", "BEARING", "BRG", "BELT"], "wear"
    ),
    "crash words": _kw(["LEVER", "LVR", "MIRROR", "FENDER", "FLASHER", "FOOTREST"], "crash"),
    "colour code": lambda d, s: (
        T["cosmetic"] if re.search(r"\((RED|BLK|BLU|WHT|MAT GRY)\)", d) else ABSTAIN
    ),
    "cosmetic words": _kw(["EMBLEM", "GRAPHIC", "PANEL"], "cosmetic"),
    "engine words": _kw(
        ["PISTON", "RING", "VALVE", "CAMSHAFT", "CRANKCASE", "CYLINDER", "CYL"], "engine"
    ),
    "gasket is engine": _kw(["GASKET", "GSKT"], "engine"),  # wrong for drain-plug gaskets
    "cover is cosmetic": _kw(["COVER", "CVR"], "cosmetic"),  # wrong for crankcase and plain covers
    "plate is wear": _kw(["PLATE"], "wear"),  # wrong for number and pressure plates
    "engine sections": _section(
        {"CYLINDER HEAD", "CRANKSHAFT & PISTON", "CAMSHAFT & CHAIN", "CRANKCASE COVER"}, "engine"
    ),
    "brake and drive sections": _section({"FRONT BRAKE", "REAR BRAKE", "DRIVE"}, "wear"),
    "body section": _section({"BODY"}, "cosmetic"),  # wrong for plain side covers
    # Added after error analysis on the tuning half of the gold set (never the reported
    # half): service parts clustered in these sections and no rule used them.
    "service sections": _section({"ENGINE OIL", "INTAKE"}, "service"),
}


def apply(df: pd.DataFrame) -> np.ndarray:
    """Votes matrix (parts x LFs), ABSTAIN where a rule is silent."""
    return np.array(
        [
            [lf(d, s) for lf in LFS.values()]
            for d, s in zip(df["Material_description"], df["section"], strict=True)
        ]
    )


def majority(votes: np.ndarray) -> np.ndarray:
    out = np.full(len(votes), ABSTAIN)
    for i, row in enumerate(votes):
        v = row[row != ABSTAIN]
        if v.size:
            counts = np.bincount(v, minlength=K)
            top = np.flatnonzero(counts == counts.max())
            if len(top) == 1:
                out[i] = top[0]
    return out


def label_model(
    votes: np.ndarray, iters: int = 50, acc_prior: tuple[float, float] = (4.0, 2.0)
) -> tuple[np.ndarray, np.ndarray]:
    """One-coin Dawid-Skene by EM (MAP). Returns class probabilities (n, K) and LF accuracies
    (NaN for rules whose accuracy is not identifiable and was held at the prior)."""
    n, m = votes.shape
    acc = np.full(m, 0.7)
    prior = np.full(K, 1 / K)
    fired = votes != ABSTAIN
    overlap = np.array([(fired[fired[:, j]].sum(axis=1) > 1).sum() for j in range(m)])
    identifiable = overlap >= MIN_OVERLAP
    acc[~identifiable] = (acc_prior[0] - 1) / (acc_prior[0] + acc_prior[1] - 2)
    for _ in range(iters):
        log_p = np.tile(np.log(prior), (n, 1))
        for j in range(m):
            f = fired[:, j]
            onehot = np.zeros((f.sum(), K), bool)
            onehot[np.arange(f.sum()), votes[f, j]] = True
            log_p[f] += np.where(onehot, np.log(acc[j]), np.log((1 - acc[j]) / (K - 1)))
        post = np.exp(log_p - log_p.max(axis=1, keepdims=True))
        post /= post.sum(axis=1, keepdims=True)
        covered = fired.any(axis=1)
        a, b = acc_prior
        for j in np.flatnonzero(identifiable):
            f = fired[:, j]
            if f.any():
                correct = post[f, votes[f, j]].sum()
                acc[j] = np.clip((correct + a - 1) / (f.sum() + a + b - 2), 0.5, 0.99)
        smooth = 0.1 * covered.sum() / K
        prior = (post[covered].sum(axis=0) + smooth) / (covered.sum() + K * smooth)
    post[~fired.any(axis=1)] = np.nan  # no evidence: no label
    return post, np.where(identifiable, acc, np.nan)
