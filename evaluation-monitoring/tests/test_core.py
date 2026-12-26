import json, sys
from pathlib import Path
import numpy as np, pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evalwatch import evaluators as ev
from evalwatch.gate import compare
from evalwatch.monitor import Monitor, PrometheusMetrics, Rule
from evalwatch.stats import auroc, bootstrap_ci, classification
from evalwatch.tracing import Store, Tracer, redact, trace_id

def test_numbers_reads_digits_words_and_separators():
    assert ev.numbers("Pay 10,000 dollars in fifteen days at 1.5%.") == {10000, 15, 1.5}

def test_number_support_flags_a_number_missing_from_context():
    assert ev.number_support("due in 15 days", "due in 45 days") == 0
    assert ev.number_support("due in 15 days", "you have fifteen days") == 1
    assert ev.number_support("due in 15 days", "no figure here") == 1

@pytest.mark.parametrize("text,expected", [
    ("I do not have that information.", True), ("The reference text does not contain this.", True),
    ("The late fee is 2%.", False), ("No, cheques are not accepted.", False), ("Unused commitment does not roll over.", False), ("You do not have to pay it during the review.", False)])
def test_refusal(text, expected):
    assert ev.is_refusal(text) is expected

def test_fact_match_needs_every_group():
    assert ev.fact_match("At 80% and 100%", [["80%"], ["100%"]])
    assert not ev.fact_match("At 80%", [["80%"], ["100%"]])

def test_fact_match_respects_digit_boundaries():
    assert not ev.fact_match("within 15 days", [["5 day"]])
    assert not ev.fact_match("a 12% discount", [["2%"]])
    assert ev.fact_match("costs $49 per month", [["49"]])

def test_classification_and_auroc_by_hand():
    m = classification([1, 1, 0, 0], [1, 0, 1, 0])
    assert (m["precision"], m["recall"], m["accuracy"], m["kappa"]) == (.5, .5, .5, 0)
    assert auroc([1, 1, 0, 0], [.9, .4, .5, .1]) == .75

def test_bootstrap_interval_contains_mean_and_is_wider_for_groups():
    x = np.repeat([0, 1] * 10, 5).astype(float)
    plain, grouped = bootstrap_ci(x), bootstrap_ci(x, groups=np.repeat(range(20), 5))
    assert plain[0] < .5 < plain[1] and grouped[1] - grouped[0] > plain[1] - plain[0]

def rows(values):
    return [dict(id=i, group=i, correct=v) for i, v in enumerate(values)]

def test_gate_blocks_real_drop_passes_same_and_ignores_noise():
    rules = {"correct": {"max_drop": .05}}
    good = rows([1] * 45 + [0] * 5)
    assert compare(good, good, rules)["passed"]
    assert not compare(good, rows([1] * 25 + [0] * 25), rules)["passed"]
    noisy = compare(rows([1, 0] * 10), rows([0, 1] * 9 + [0, 0]), rules)      # 5 points lower, but by chance
    assert noisy["passed"]

def make(signal="x", **kw):
    ref = [{signal: v} for v in np.random.default_rng(0).normal(1, .1, 200)]
    return Monitor(ref, [Rule("r", signal, **kw)], every=5, confirm=2)

def test_monitor_opens_after_confirmation_and_closes_on_recovery():
    m = make(z=4, min_change=.1)
    for _ in range(30): assert m.observe({"x": 1.0}) == []
    n = 0
    while not m.open: m.observe({"x": 2.0}); n += 1
    assert n % 5 == 0 and n >= 10                     # two checks in a row are needed
    for _ in range(60): m.observe({"x": 1.0})
    assert not m.open and m.history[0]["closed_at"] is not None

def test_monitor_ignores_missing_signals():
    m = make(z=4)
    for _ in range(50): assert m.observe({"x": None}) == []

def test_error_rule_works_when_reference_has_no_errors():
    m = Monitor([{"error": 0}] * 100, [Rule("e", "error", z=3, min_change=.05)])
    for i in range(60): m.observe({"error": int(i % 4 == 0)})
    assert "e" in m.open

def test_spans_are_linked_and_errors_recorded(tmp_path):
    s = Store(str(tmp_path / "t.db")); t = Tracer(s, "svc")
    with pytest.raises(ValueError):
        with t.span("root", content_question="secret") as root:
            with t.span("child", gen_ai__usage__input_tokens=5): pass
            raise ValueError
    t.flush()
    got = {r[0]: r for r in s.query("SELECT name, trace_id, span_id, parent_id, status, attributes FROM spans")}
    assert got["child"][3] == got["root"][2] and got["child"][1] == trace_id(root)
    assert json.loads(got["child"][5]) == {"gen_ai.usage.input_tokens": 5}
    assert got["root"][4] == "ERROR" and "secret" not in got["root"][5]       # content is off by default

def test_redaction():
    assert redact("mail a.b@example.com card 4111 1111 1111 1111") == "mail [email] card [card]"

def test_prometheus_output():
    from prometheus_client import generate_latest
    p = PrometheusMetrics(); p.observe(dict(latency_s=1, error=0, input_tokens=3, output_tokens=2, refusal=True)); p.alert("r", "critical", True)
    text = generate_latest(p.registry).decode()
    assert 'llm_alert_open{rule="r",severity="critical"} 1.0' in text and 'llm_tokens_total{direction="input"} 3.0' in text

def test_ratio_rule_works_both_ways():
    ref = [{"x": 2.0}] * 50
    up, down = Rule("up", "x", kind="ratio", ratio=1.5), Rule("down", "x", kind="ratio", direction="down", ratio=1.5)
    for r in (up, down): r.fit([d["x"] for d in ref])
    assert up.check([3.1] * 20)[0] and not up.check([2.9] * 20)[0]
    assert down.check([1.3] * 20)[0] and not down.check([1.4] * 20)[0]
