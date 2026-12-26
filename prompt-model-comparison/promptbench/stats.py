"""Paired statistics. Every strategy sees the same items, so tests are paired."""
from __future__ import annotations

from math import comb

import numpy as np


def bootstrap_ci(correct, samples: int = 10_000, seed: int = 0):
    """95% percentile bootstrap interval for accuracy."""
    correct = np.asarray(correct, dtype=float)
    rng = np.random.default_rng(seed)
    means = correct[rng.integers(0, len(correct), (samples, len(correct)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar(before, after):
    """Exact two-sided McNemar test. Returns (fixed, broken, p)."""
    before, after = np.asarray(before, bool), np.asarray(after, bool)
    fixed = int((~before & after).sum())
    broken = int((before & ~after).sum())
    n = fixed + broken
    if n == 0:
        return fixed, broken, 1.0
    tail = sum(comb(n, i) for i in range(min(fixed, broken) + 1)) / 2**n
    return fixed, broken, min(1.0, 2 * tail)


def holm(p_values):
    """Holm-Bonferroni adjusted p-values, in the input order."""
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()
