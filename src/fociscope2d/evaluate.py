"""Compare detected foci with ground truth (used by the tests and the benchmark script)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class MatchResult:
    precision: float
    recall: float
    f1: float
    n_pred: int
    n_true: int
    pred_matched: np.ndarray
    """Bool per prediction."""
    true_matched: np.ndarray
    """Bool per ground-truth focus."""
    pairs: np.ndarray
    """(n, 2) indices (pred, true) of matched pairs."""
    double_counts: int
    """Unmatched predictions lying within 1.5 um of a ground-truth focus."""


def match_foci(pred_um: np.ndarray, true_um: np.ndarray, tol_um: float = 0.6) -> MatchResult:
    """One-to-one matching (Hungarian) of predicted and true focus positions, (y, x) in microns."""
    pred = np.asarray(pred_um, float).reshape(-1, 2)
    true = np.asarray(true_um, float).reshape(-1, 2)
    pm = np.zeros(len(pred), bool)
    tm = np.zeros(len(true), bool)
    pairs = np.zeros((0, 2), int)
    dbl = 0
    if len(pred) and len(true):
        d = np.linalg.norm(pred[:, None] - true[None], axis=2)
        cost = np.where(d <= tol_um, d, 1e6)
        r, c = linear_sum_assignment(cost)
        ok = cost[r, c] < 1e6
        pairs = np.stack([r[ok], c[ok]], axis=1)
        pm[r[ok]] = True
        tm[c[ok]] = True
        dbl = int((d[~pm] <= 1.5).any(axis=1).sum())
    tp = int(pm.sum())
    precision = tp / len(pred) if len(pred) else 1.0
    recall = tp / len(true) if len(true) else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return MatchResult(precision, recall, f1, len(pred), len(true), pm, tm, pairs, dbl)
