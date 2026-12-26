"""Rolling-window monitor. Feed it one record per request; it keeps Prometheus metrics and opens and
closes alerts by comparing the current window with a reference window of known-good traffic."""
from __future__ import annotations
from collections import deque
import numpy as np
import yaml

class Rule:
    """kind: mean  - mean of the signal moved by at least min_change and by z standard errors
       kind: ratio - the given quantile moved by at least the given ratio against the reference
       window      - how many recent requests to look at: short for sudden faults, long for small changes"""
    def __init__(self, name, signal, kind="mean", direction="up", z=4.0, min_change=0.0, ratio=1.5, quantile=0.5,
                 window=30, min_count=10, severity="warning"):
        self.name, self.signal, self.kind, self.severity, self.window, self.min_count = name, signal, kind, severity, window, min_count
        self.sign, self.z, self.min_change, self.ratio, self.quantile = (1 if direction == "up" else -1), z, min_change, ratio, quantile

    def fit(self, values):
        v = np.array([x for x in values if x is not None], float)
        self.n_ref, mean = len(v), v.mean()
        # The floor keeps a signal that never varied in the reference (such as zero errors) testable.
        self.ref_std = max(v.std(), 0.05 * max(abs(mean), 1.0))
        self.reference = float(mean if self.kind == "mean" else np.quantile(v, self.quantile))

    def check(self, values) -> tuple[bool, float | None]:
        v = np.array([x for x in values if x is not None], float)
        if len(v) < self.min_count:
            return False, None
        if self.kind == "ratio":
            value = float(np.quantile(v, self.quantile))
            return (value > self.ratio * self.reference if self.sign > 0 else value < self.reference / self.ratio), value
        value = float(v.mean())
        change = self.sign * (value - self.reference)
        se = self.ref_std * np.sqrt(1 / len(v) + 1 / self.n_ref)
        return bool(change >= self.min_change and change >= self.z * se), value

def load_rules(path: str) -> tuple[dict, list[Rule]]:
    cfg = yaml.safe_load(open(path))
    return cfg["monitor"], [Rule(**r) for r in cfg["rules"]]

class Monitor:
    def __init__(self, reference: list[dict], rules: list[Rule], every=5, confirm=2, metrics=None, store=None):
        self.rules, self.every, self.confirm = rules, every, confirm
        self.recent = deque(maxlen=max(r.window for r in rules))
        self.metrics, self.store, self.count = metrics, store, 0
        self.breaches = {r.name: 0 for r in rules}
        self.open: dict[str, dict] = {}
        self.history: list[dict] = []
        for r in rules:
            r.fit([x.get(r.signal) for x in reference])

    def observe(self, record: dict) -> list[dict]:
        """Returns the alerts opened by this request."""
        self.recent.append(record); self.count += 1
        if self.metrics:
            self.metrics.observe(record)
        opened = []
        if self.count % self.every:
            return opened
        recent = list(self.recent)
        for r in self.rules:
            breached, value = r.check([x.get(r.signal) for x in recent[-r.window:]])
            self.breaches[r.name] = self.breaches[r.name] + 1 if breached else 0
            if self.breaches[r.name] >= self.confirm and r.name not in self.open:
                alert = dict(rule=r.name, severity=r.severity, opened_at=self.count, closed_at=None, value=value, reference=r.reference)
                self.open[r.name] = alert; self.history.append(alert); opened.append(alert)
            elif not breached and r.name in self.open:
                alert = self.open.pop(r.name); alert["closed_at"] = self.count
                self._save(alert)
            if self.metrics:
                self.metrics.alert(r.name, r.severity, r.name in self.open)
        return opened

    def _save(self, a):
        if self.store:
            self.store.write("INSERT INTO alerts VALUES(?,?,?,?,?,?)",
                             [(a["rule"], a["severity"], a["opened_at"], a["closed_at"], a["value"], a["reference"])])

    def finish(self):
        for a in self.open.values():
            self._save(a)

class PrometheusMetrics:
    def __init__(self, registry=None):
        from prometheus_client import Counter, Gauge, Histogram, CollectorRegistry
        self.registry = registry or CollectorRegistry()
        kw = dict(registry=self.registry)
        self.requests = Counter("llm_requests_total", "Requests by outcome", ["outcome"], **kw)
        self.latency = Histogram("llm_request_seconds", "End to end latency", buckets=(.5, 1, 2, 4, 6, 8, 12, 20, 40), **kw)
        self.tokens = Counter("llm_tokens_total", "Tokens by direction", ["direction"], **kw)
        self.quality = Counter("llm_judged_answers_total", "Sampled answers by judge verdict", ["verdict"], **kw)
        self.refusals = Counter("llm_refusals_total", "Answers that declined", **kw)
        self.alerts = Gauge("llm_alert_open", "1 while the alert is open", ["rule", "severity"], **kw)

    def observe(self, r):
        self.requests.labels("error" if r.get("error") else "ok").inc()
        self.latency.observe(r["latency_s"])
        for d in ("input", "output"):
            self.tokens.labels(d).inc(r.get(f"{d}_tokens") or 0)
        if r.get("groundedness") is not None:
            self.quality.labels("supported" if r["groundedness"] else "unsupported").inc()
        if r.get("refusal"):
            self.refusals.inc()

    def alert(self, rule, severity, is_open):
        self.alerts.labels(rule, severity).set(int(is_open))
