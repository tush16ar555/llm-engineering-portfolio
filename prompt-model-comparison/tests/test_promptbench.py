import json
from decimal import Decimal

import pytest

from promptbench import stats
from promptbench.banking import Banking
from promptbench.billing import Billing, amount_due
from promptbench.providers import MissingKey, Reply, build
from promptbench.run import load_models, run


@pytest.fixture(scope="module")
def banking():
    return Banking()


@pytest.fixture(scope="module")
def billing():
    return Billing()


def test_banking_examples_never_contain_an_evaluated_message(banking):
    pool = {r["text"].lower() for r in banking.pool}
    for rows in banking.splits.values():
        assert not pool & {r["text"].lower() for r in rows}


def test_banking_test_split_is_balanced(banking):
    labels = [r["label"] for r in banking.splits["test"]]
    assert len(labels) == 154 and all(labels.count(x) == 2 for x in banking.labels)


@pytest.mark.parametrize("reply, expected", [
    ("card_arrival", "card_arrival"),
    ("Intent: **card arrival**.", "card_arrival"),
    ("reverted_card_payment", "reverted_card_payment?"),
    ("refund_not_showing_up", "Refund_not_showing_up"),
    ("card_lost_in_space", None),
    ("", None),
])
def test_banking_parse(banking, reply, expected):
    assert banking.parse("zero_shot", reply) == expected


def test_banking_reasoning_uses_the_last_marked_line(banking):
    text = "Intent: maybe pin_blocked or change_pin.\nIntent: change_pin"
    assert banking.parse("reason_first", text) == "change_pin"


@pytest.mark.parametrize("usage, due", [(500, "200.00"), (1000, "200.00"), (3000, "240.00"), (0, "200.00")])
def test_amount_due(usage, due):
    assert amount_due(usage, 1000, "0.10", "0.07", 200) == Decimal(due)


def test_billing_truth_is_consistent(billing):
    for rows in billing.splits.values():
        for item in rows:
            due, billed = Decimal(item["due"]), Decimal(item["billed"])
            assert due == amount_due(item["usage"], **item["terms"])
            assert (item["verdict"] == "correct") == (due == billed) == (item["kind"] == "clean")


def test_billing_splits_do_not_overlap(billing):
    dev, test, shots = ({i["text"] for i in rows} for rows in
                        (billing.splits["dev"], billing.splits["test"], billing.shots))
    assert not dev & test and not shots & (dev | test)


def test_extraction_strategy_computes_in_code(billing):
    item = billing.splits["dev"][3]
    facts = {**item["terms"], "usage": f"{item['usage']:,}", "billed": f"${item['billed']}"}
    assert billing.score("extract_then_compute", item, json.dumps(facts))["correct"]
    assert not billing.score("extract_then_compute", item, "no json here")["valid"]


def test_lucky_verdict_with_wrong_amount_is_not_correct(billing):
    item = billing.splits["dev"][0]
    score = billing.score("zero_shot", item, json.dumps({"amount_due": 1, "verdict": item["verdict"]}))
    assert score["verdict_correct"] and not score["correct"]


def test_mcnemar_and_holm():
    assert stats.mcnemar([1, 1, 0, 0], [1, 1, 0, 0]) == (0, 0, 1.0)
    fixed, broken, p = stats.mcnemar([0] * 6, [1] * 6)
    assert (fixed, broken) == (6, 0) and p == pytest.approx(2 / 64)
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


class Oracle:
    calls = 0

    def complete(self, system, user, max_tokens):
        self.calls += 1
        return Reply('{"amount_due": 0, "verdict": "correct"}', 1, 1, 0.0, "stop")


def test_run_resumes_without_repeating_calls(tmp_path, billing):
    client = Oracle()
    for _ in range(2):
        run("fake", client, billing, ["zero_shot"], "dev", tmp_path, workers=2, limit=5)
    assert client.calls == 5
    assert len((tmp_path / "billing__fake.jsonl").read_text().splitlines()) == 5


def test_every_configured_model_builds_or_asks_for_its_key(monkeypatch):
    for name, cfg in load_models().items():
        if "key_env" in cfg:
            monkeypatch.delenv(cfg["key_env"], raising=False)
            with pytest.raises(MissingKey):
                build(cfg)
        else:
            build(cfg)


def _serve(reply: dict):
    """A local stand-in for a provider's HTTP API. Records the last request."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["headers"] = {k.lower(): v for k, v in self.headers.items()}
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            payload = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


def test_openai_style_request(monkeypatch):
    server, seen = _serve({"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 3, "completion_tokens": 1}})
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    cfg = {**load_models()["gpt"], "base_url": f"http://127.0.0.1:{server.server_port}/v1"}
    reply = build(cfg).complete("sys", "user", 24)
    server.shutdown()
    assert (reply.text, reply.prompt_tokens) == ("hi", 3)
    assert seen["path"] == "/v1/chat/completions" and seen["headers"]["authorization"] == "Bearer test-key"
    assert seen["body"]["max_completion_tokens"] == 4000 and "temperature" not in seen["body"]


def test_claude_request(monkeypatch):
    pytest.importorskip("anthropic")
    server, seen = _serve({"id": "msg_1", "type": "message", "role": "assistant", "model": "m",
                           "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn",
                           "stop_sequence": None, "usage": {"input_tokens": 3, "output_tokens": 1}})
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    reply = build(load_models()["claude"]).complete("sys", "user", 24)
    server.shutdown()
    assert (reply.text, reply.stop) == ("hi", "end_turn")
    assert seen["path"] == "/v1/messages" and seen["body"]["system"] == "sys"
    assert "temperature" not in seen["body"] and seen["body"]["output_config"] == {"effort": "low"}
