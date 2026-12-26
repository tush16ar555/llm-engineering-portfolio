"""Pure functions that turn request timings into latency and throughput figures."""
import math


def percentile(values, q):
    """Linear interpolation between closest ranks; q in [0, 100]."""
    if not values:
        raise ValueError("no values")
    s = sorted(values)
    pos = (len(s) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def summarize(requests, wall_s):
    """requests: dicts with start, first, end (seconds) and output_tokens."""
    ttft = [r["first"] - r["start"] for r in requests]
    e2e = [r["end"] - r["start"] for r in requests]
    # Mean time per token after the first one, for each request.
    tpot = [(r["end"] - r["first"]) / (r["output_tokens"] - 1) for r in requests if r["output_tokens"] > 1]
    tokens = sum(r["output_tokens"] for r in requests)
    return {
        "requests": len(requests),
        "output_tokens": tokens,
        "wall_s": wall_s,
        "output_tok_s": tokens / wall_s,
        "req_per_min": 60 * len(requests) / wall_s,
        "ttft_p50_s": percentile(ttft, 50), "ttft_p95_s": percentile(ttft, 95),
        "tpot_p50_ms": 1000 * percentile(tpot, 50) if tpot else None,
        "e2e_p50_s": percentile(e2e, 50), "e2e_p95_s": percentile(e2e, 95),
    }


def mcnemar_exact(a_only, b_only):
    """Two-sided exact p-value for paired right/wrong answers of two models."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(a_only, b_only) + 1)) / 2 ** n
    return min(1.0, 2 * tail)
