"""Release gate: compares a candidate run with the baseline run, item by item."""
from __future__ import annotations
import numpy as np
from .stats import bootstrap_ci

def compare(baseline: list[dict], candidate: list[dict], rules: dict) -> dict:
    """A metric blocks the release when the drop is larger than max_drop and the 95% interval of the
    paired difference excludes zero. The interval stops a small, noisy test set from blocking on luck."""
    base = {r["id"]: r for r in baseline}
    checks = []
    for metric, rule in rules.items():
        pairs = [(base[r["id"]][metric], r[metric], r["group"]) for r in candidate
                 if r.get(metric) is not None and base[r["id"]].get(metric) is not None]
        b, c = np.array([p[0] for p in pairs], float), np.array([p[1] for p in pairs], float)
        sign = 1 if rule.get("higher_is_better", True) else -1
        diff = sign * (c - b)
        lo, hi = bootstrap_ci(diff, groups=[p[2] for p in pairs])
        checks.append(dict(metric=metric, n=len(pairs), baseline=float(b.mean()), candidate=float(c.mean()),
                           change=float(diff.mean()), ci95=[lo, hi], blocked=bool(diff.mean() < -rule["max_drop"] and hi < 0)))
    return dict(passed=not any(c["blocked"] for c in checks), checks=checks)
