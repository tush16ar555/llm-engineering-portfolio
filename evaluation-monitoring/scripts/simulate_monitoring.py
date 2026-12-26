"""Fault-injection test of the monitor. Each run replays recorded, real model responses in random
order: 200 normal requests, then 200 with a fault. Latency and error faults are arithmetic on the
recorded values; the other faults use responses recorded with that fault really in place."""
import json, sys, time
import numpy as np
from common import RESULTS, ROOT, save
from evalwatch.monitor import Monitor, load_rules

RUNS, SEED0 = int(sys.argv[1]) if len(sys.argv) > 1 else 200, int(sys.argv[2]) if len(sys.argv) > 2 else 0
SAMPLE = 0.5                                       # share of answers sent to the judge
KEYS = ("latency_s", "output_tokens", "input_tokens", "top_score", "retrieval_overlap", "groundedness", "refusal")
def pool(c): return [dict({k: r[k] for k in KEYS}, error=0, answerable="retrieved" in r) for r in json.loads((RESULTS / f"scored_{c}.json").read_text())]
P = {c: pool(c) for c in ("normal", "model_swap", "bad_index", "off_topic", "verbose")}

def draw(rng, c):
    """One request: 10% of billing questions are ones the knowledge base does not answer."""
    rows = P[c]
    if c in ("normal", "model_swap", "bad_index"):
        want = rng.random() >= .10
        rows = [r for r in rows if r["answerable"] == want]
    r = dict(rows[rng.integers(len(rows))])
    if rng.random() > SAMPLE: r["groundedness"] = None
    return r
def slow(rng):
    r = draw(rng, "normal"); r["latency_s"] *= 2; return r
def failing(rng, share):
    r = draw(rng, "normal")
    if rng.random() < share: r.update(error=1, output_tokens=None, groundedness=None, refusal=None)
    return r
def mix(c, share): return lambda rng: draw(rng, c if rng.random() < share else "normal")

FAULTS = {
    "Provider twice as slow":           (slow, "high_latency"),
    "15% of calls fail":                (lambda rng: failing(rng, .15), "error_rate"),
    "Search index broken":              (mix("bad_index", 1), "retrieval_mismatch"),
    "Search index broken for 30% of requests": (mix("bad_index", .3), "retrieval_drift"),
    "Swapped to a smaller model":       (mix("model_swap", 1), "unusually_fast"),
    "Prompt change, long answers":      (mix("verbose", 1), "long_answers"),
    "40% of questions off topic":       (mix("off_topic", .4), "topic_drift"),
    "No fault":                         (mix("normal", 1), None),
}
cfg, _ = load_rules(str(ROOT / "config/rules.yaml"))
t, out, example = time.time(), {}, {}
for name, (fault, expected) in FAULTS.items():
    delays, right, false_alarms, first, clean_rules = [], 0, 0, {}, {}
    for s in range(SEED0, SEED0 + RUNS):
        rng = np.random.default_rng([s, len(name)])
        _, rules = load_rules(str(ROOT / "config/rules.yaml"))
        m = Monitor([draw(rng, "normal") for _ in range(200)], rules, **cfg)
        for i in range(400):
            m.observe(draw(rng, "normal") if i < 200 else fault(rng))
        early = [a for a in m.history if a["opened_at"] <= 200]
        late = [a for a in m.history if a["opened_at"] > 200]
        false_alarms += bool(early)
        for a in early: clean_rules[a["rule"]] = clean_rules.get(a["rule"], 0) + 1
        if late:
            delays.append(late[0]["opened_at"] - 200)
            first[late[0]["rule"]] = first.get(late[0]["rule"], 0) + 1
            right += any(a["rule"] == expected for a in late)
    out[name] = dict(expected_rule=expected, detected=len(delays) / RUNS, expected_rule_fired=right / RUNS if expected else None,
                     median_requests_to_alert=float(np.median(delays)) if delays else None, p90_requests_to_alert=float(np.percentile(delays, 90)) if delays else None,
                     first_alert=first, runs_with_false_alarm_before_fault=false_alarms / RUNS, false_alarm_rules=clean_rules)
    print(f"{name:32s} detected {out[name]['detected']:.0%}  expected rule {out[name]['expected_rule_fired']}  median {out[name]['median_requests_to_alert']}  false alarms before {false_alarms}/{RUNS}", first, clean_rules)
total = sum(v["runs_with_false_alarm_before_fault"] for v in out.values()) / len(out)
print("false alarm share over all clean first halves", total, round(time.time() - t), "s")
save("monitoring_simulation" if SEED0 == 0 else "monitoring_simulation_tuning", dict(runs_per_fault=RUNS, judge_sample=SAMPLE, false_alarm_share_per_200_clean_requests=total, faults=out))
