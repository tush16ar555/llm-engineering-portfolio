from __future__ import annotations
import numpy as np

def bootstrap_ci(values, stat=np.mean, n=4000, seed=0, groups=None) -> tuple[float, float]:
    """95% percentile interval. With groups, whole groups are resampled (questions on one article are not independent)."""
    rng, values = np.random.default_rng(seed), np.asarray(values)
    if groups is None:
        idx = [rng.integers(0, len(values), len(values)) for _ in range(n)]
    else:
        members = [np.flatnonzero(np.asarray(groups) == g) for g in dict.fromkeys(groups)]
        idx = [np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))]) for _ in range(n)]
    out = [stat(values[i]) for i in idx]
    return tuple(float(x) for x in np.nanpercentile(out, [2.5, 97.5]))

def classification(labels, flags) -> dict:
    """labels and flags are 1 for a bad (ungrounded) answer."""
    y, f = np.asarray(labels, bool), np.asarray(flags, bool)
    tp, fp, fn, tn = int((y & f).sum()), int((~y & f).sum()), int((y & ~f).sum()), int((~y & ~f).sum())
    p, r = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
    n = len(y); po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n**2
    return dict(n=n, tp=tp, fp=fp, fn=fn, tn=tn, accuracy=po, precision=p, recall=r,
                f1=2 * p * r / (p + r) if p + r else 0.0, kappa=(po - pe) / (1 - pe) if pe < 1 else 0.0)

def auroc(labels, badness) -> float:
    y, s = np.asarray(labels, bool), np.asarray(badness, float)
    d = s[y][:, None] - s[~y][None, :]
    return float(((d > 0) + 0.5 * (d == 0)).mean())
