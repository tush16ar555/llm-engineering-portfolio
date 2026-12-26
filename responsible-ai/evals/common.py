import json
import os
from pathlib import Path

DATA = Path(os.environ.get("GUARDKIT_DATA", Path.home() / "data"))
MODELS = Path(os.environ.get("GUARDKIT_MODELS", Path.home() / "models"))
CACHE = Path(os.environ.get("GUARDKIT_CACHE", Path.home() / ".cache/guardkit"))
RESULTS = Path(__file__).parent.parent / "results"


def save(name, obj):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(obj, indent=2) + "\n")
    print(json.dumps(obj, indent=2))


def wilson(k, n, z=1.96):
    """95% interval for a proportion."""
    if not n:
        return [0.0, 0.0]
    p, d = k / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5
    return [round(max(0, (mid - half) / d), 3), round(min(1, (mid + half) / d), 3)]


def rate(k, n):
    return {"k": int(k), "n": int(n), "rate": round(k / n, 3) if n else None, "ci95": wilson(k, n)}
