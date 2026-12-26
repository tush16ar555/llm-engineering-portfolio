import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest

from app.assistant import is_grounded

from .conftest import auth

BALANCE = "How much is outstanding for Kestrel Foods"


def sql(query: str, *args):
    with psycopg.connect(os.environ["TEST_ADMIN_DATABASE_URL"], autocommit=True) as conn:
        cur = conn.execute(query, args)
        return cur.fetchall() if cur.description else None


def events(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        kind, data = block.split("\n", 1)
        out.append((kind.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


# --- authentication, scopes, isolation

@pytest.mark.parametrize("headers", [{}, auth("wrong"), {"Authorization": "Basic x"}])
def test_rejects_missing_or_unknown_key(api, headers):
    r = api().post("/v1/assist", json={"question": BALANCE}, headers=headers)
    assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"


def test_figures_match_an_independent_query(api):
    d = api().ask(BALANCE).json()
    [(owed,)] = sql("""SELECT sum(total - amount_paid) FROM billing.invoices i
                       JOIN billing.customers c ON c.id = i.customer_id WHERE c.name = 'Kestrel Foods'""")
    assert d["tool"] == "get_account_balance" and d["data"]["outstanding"] == f"{owed:.2f}"
    assert d["simulated"] is True


def test_tenant_cannot_reach_another_tenants_records(api):
    c = api()
    [(number,)] = sql("SELECT invoice_number FROM billing.invoices WHERE tenant_id = 2 LIMIT 1")
    mine, theirs = c.ask(f"Show {number}", "demo-tenant2-full").json(), c.ask(f"Show {number}").json()
    assert mine["data"]["status"] == "ok"
    assert theirs["data"] == {"status": "invoice_not_found", "searched_for": number}


def test_database_itself_blocks_cross_tenant_access(database):
    with psycopg.connect(os.environ["TEST_DATABASE_URL"]) as conn:
        count = "SELECT count(*) FROM billing.invoices"
        assert conn.execute(count).fetchone() == (0,)  # no tenant set: nothing is visible
        conn.execute("SELECT set_config('app.tenant_id', '1', true)")
        assert conn.execute(count + " WHERE tenant_id = 2").fetchone() == (0,)
        assert conn.execute(count).fetchone() == (480,)
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("""INSERT INTO billing.service_requests (tenant_id, customer_id, category, summary)
                            VALUES (2, 41, 'other', 'x')""")


def test_invoice_change_direction_is_stated_by_code(api):
    d = api().ask("Why did the bill change for Fernhollow Foods in 2026-08").json()
    assert d["answer_source"] == "template" and d["data"]["change"] == "-93.56"
    assert "bill fell by 93.56 between 2026-07 and 2026-08" in d["answer"]


def test_ambiguous_customer_is_asked_about_not_guessed(api):
    d = api().ask("How much is outstanding for Kestrel").json()
    assert d["data"]["matches"] == ["Kestrel Foods", "Kestrel Logistics"] and "Which one" in d["answer"]


def test_sql_wildcards_and_injection_are_plain_text(api, upstream):
    c = api(providers="local", local_base_url=upstream.url + "/v1")
    for name in ("%", "_", "'; DROP TABLE billing.invoices; --"):
        upstream.plan = {"tool": "get_account_balance", "customer": name}
        assert c.ask(f"balance {name}").json()["data"]["status"] == "customer_not_found"
    assert sql("SELECT count(*) FROM billing.invoices") == [(960,)]


# --- changes need confirmation

def test_write_is_proposed_then_confirmed_exactly_once(api):
    c, count = api(), "SELECT count(*) FROM billing.service_requests"
    before = sql(count)[0][0]
    d = c.ask("Raise a dispute for Dunmore Foods").json()
    assert sql(count)[0][0] == before
    url = f"/v1/actions/{d['pending_action']['id']}/confirm"
    with ThreadPoolExecutor(8) as pool:
        replies = [r.json() for r in pool.map(lambda _: c.post(url, headers=auth()), range(8))]
    assert sql(count)[0][0] == before + 1
    assert sorted(r["repeated"] for r in replies) == [False] + [True] * 7
    assert len({r["result"]["service_request_id"] for r in replies}) == 1


def test_action_scope_tenant_and_expiry(api):
    c = api()
    q = "Raise a dispute for Dunmore Foods"
    assert c.ask(q, "demo-tenant1-readonly").status_code == 403
    action = c.ask(q).json()["pending_action"]["id"]
    url = f"/v1/actions/{action}/confirm"
    assert c.post(url, headers=auth("demo-tenant1-readonly")).status_code == 403
    assert c.post(url, headers=auth("demo-tenant2-full")).status_code == 404
    sql("UPDATE gateway.actions SET expires_at = now() - interval '1 second' WHERE id = %s", uuid.UUID(action))
    assert c.post(url, headers=auth()).status_code == 410


# --- limits

def test_rate_limit_and_retry_after(api):
    c = api()
    assert c.ask(BALANCE, "demo-tenant1-slow").status_code == 200
    r = c.ask(BALANCE, "demo-tenant1-slow")
    assert r.status_code == 429 and 1 <= int(r.headers["Retry-After"]) <= 12
    assert c.ask(BALANCE).status_code == 200  # another key of the same tenant is unaffected


def test_daily_token_quota(api):
    c = api(daily_token_quota=1)
    assert c.ask(BALANCE).status_code == 200
    assert c.ask(BALANCE).json()["error"]["code"] == "quota_exceeded"


def test_overload_is_refused_quickly_and_admitted_work_finishes(api):
    c = api(simulated_latency_ms=400, llm_max_concurrency=1, llm_max_queue=1)
    with ThreadPoolExecutor(8) as pool:
        replies = list(pool.map(lambda i: c.ask(f"What is outstanding for Kestrel Foods {i}"), range(8)))
    codes = [r.status_code for r in replies]
    assert set(codes) == {200, 503} and codes.count(200) >= 2
    shed = next(r for r in replies if r.status_code == 503)
    assert shed.json()["error"]["code"] == "overloaded" and "Retry-After" in shed.headers


# --- caching

def test_cache_skips_the_model_but_never_serves_stale_figures(api):
    c = api()
    first, second = c.ask(BALANCE).json(), c.ask(BALANCE).json()
    assert first["tokens"] > 0 and second["tokens"] == 0
    assert second["cache"] == {"plan": "hit", "answer": "hit"} and second["answer"] == first["answer"]
    pick = """(SELECT i.id FROM billing.invoices i JOIN billing.customers c ON c.id = i.customer_id
              WHERE c.name = 'Kestrel Foods' ORDER BY i.id LIMIT 1)"""
    sql(f"UPDATE billing.invoices SET amount_paid = amount_paid - 10 WHERE id = {pick}")
    try:
        third = c.ask(BALANCE).json()
    finally:
        sql(f"UPDATE billing.invoices SET amount_paid = amount_paid + 10 WHERE id = {pick}")
    assert third["cache"] == {"plan": "hit", "answer": "miss"}
    assert float(third["data"]["outstanding"]) == pytest.approx(float(first["data"]["outstanding"]) + 10)


# --- providers

def test_failover_then_circuit_opens(api, upstream):
    upstream.mode = "error"
    c = api(providers="local,simulated", local_base_url=upstream.url + "/v1", breaker_failures=2)
    d = c.ask(BALANCE).json()
    assert d["provider"] == "simulated" and d["simulated"] is True
    assert len(upstream.calls) == 2  # plan and answer each tried the primary once, which opened the circuit
    c.ask(BALANCE + " now")
    assert len(upstream.calls) == 2


def test_circuit_closes_after_recovery(api, upstream):
    upstream.mode, upstream.plan = "error", {"tool": "get_account_balance", "customer": "Kestrel Foods"}
    c = api(providers="local,simulated", local_base_url=upstream.url + "/v1", breaker_failures=1, breaker_reset_s=0.2)
    assert c.ask(BALANCE).json()["provider"] == "simulated"
    upstream.mode = "ok"
    time.sleep(0.25)
    assert c.ask(BALANCE).json()["provider"] == "local"


def test_all_providers_down(api):
    r = api(providers="local", local_base_url="http://127.0.0.1:9/v1").ask(BALANCE)
    assert r.status_code == 503 and r.json()["error"]["code"] == "model_unavailable"


def test_invalid_plan_is_retried_once_then_rejected(api, upstream):
    upstream.plan = {"tool": "explain_invoice_change", "customer": "Kestrel Foods", "month": "October"}
    r = api(providers="local", local_base_url=upstream.url + "/v1").ask("why did it change")
    assert r.status_code == 502 and len(upstream.calls) == 2
    assert "rejected" in upstream.calls[1][1]["messages"][1]["content"]


def test_lookup_survives_losing_the_model_before_the_wording(api, upstream):
    upstream.plan, upstream.mode = {"tool": "get_account_balance", "customer": "Kestrel Foods"}, "error_on_answer"
    r = api(providers="local", local_base_url=upstream.url + "/v1").ask(BALANCE)
    assert r.status_code == 200 and r.json()["answer_source"] == "template"


def test_invented_customer_is_refused(api, upstream):
    upstream.plan = {"tool": "get_account_balance", "customer": "Kestrel Foods"}
    d = api(providers="local", local_base_url=upstream.url + "/v1").ask("How much do they owe?").json()
    assert d["tool"] == "unsupported" and d["data"] is None


def test_unusable_replies_do_not_open_the_circuit(api, upstream):
    upstream.plan, upstream.stop_reason = {"tool": "get_account_balance", "customer": "Kestrel Foods"}, "refusal"
    c = api(providers="anthropic", anthropic_api_key="test", anthropic_base_url=upstream.url, breaker_failures=1)
    assert c.ask(BALANCE).status_code == 503
    upstream.stop_reason = "end_turn"
    assert c.ask(BALANCE).status_code == 200


def test_all_customers_tool_is_rejected_when_one_customer_is_named(api, upstream):
    upstream.plan, upstream.named = {"tool": "list_overdue_customers", "limit": 5}, "Kestrel Foods"
    r = api(providers="local", local_base_url=upstream.url + "/v1").ask("Which invoices of Kestrel Foods are overdue?")
    assert r.status_code == 502
    first, second = (json.dumps(body["response_format"]) for _, body in upstream.calls)
    assert "list_overdue_customers" in first and "list_overdue_customers" not in second


@pytest.mark.parametrize("answer,ok", [
    ("It rose from 1,000.50 in June 2026 to 1,200 in July.", True),
    ("It rose from 1,000.50 in July 2026 to 1,200 in August.", False),
    ("It rose by 199.50.", True),
    ("It rose by 200.", False),
    ("", False)])
def test_grounding_check(answer, ok):
    data = {"previous_month": "2026-06", "month": "2026-07", "previous_total": "1000.50",
            "current_total": "1200.00", "change": "199.50"}
    assert is_grounded(answer, data) is ok


def test_answer_with_an_invented_figure_is_replaced(api, upstream):
    upstream.plan = {"tool": "get_account_balance", "customer": "Kestrel Foods"}
    upstream.answer = "Kestrel Foods owes 99,999.99 dollars."
    d = api(providers="local", local_base_url=upstream.url + "/v1").ask(BALANCE).json()
    assert d["answer_source"] == "template" and "99,999.99" not in d["answer"]
    assert d["data"]["outstanding"] in d["answer"]


def test_claude_adapter_request_and_reply(api, upstream):
    upstream.plan = {"tool": "get_account_balance", "customer": "Kestrel Foods"}
    c = api(providers="anthropic", anthropic_api_key="test", anthropic_base_url=upstream.url)
    d = c.ask(BALANCE).json()
    assert d["provider"] == "anthropic" and d["answer"] == "They owe nothing." and d["tokens"] == 30
    headers, body = upstream.calls[0]
    assert "test" in (headers.get("x-api-key"), headers.get("authorization", "").removeprefix("Bearer "))
    assert body["output_config"]["format"]["type"] == "json_schema" and "temperature" not in body


def test_claude_refusal_is_not_used_as_an_answer(api, upstream):
    upstream.plan, upstream.stop_reason = {"tool": "get_account_balance", "customer": "Kestrel Foods"}, "refusal"
    c = api(providers="anthropic", anthropic_api_key="test", anthropic_base_url=upstream.url)
    assert c.ask(BALANCE).status_code == 503


# --- streaming

def test_stream_order_and_final_answer(api, upstream):
    upstream.plan = {"tool": "get_account_balance", "customer": "Kestrel Foods"}
    c = api(providers="local", local_base_url=upstream.url + "/v1")
    got = events(c.post("/v1/assist/stream", json={"question": BALANCE}, headers=auth()).text)
    assert [k for k, _ in got] == ["data", "delta", "delta", "delta", "done"]
    assert got[-1][1]["answer"] == "They owe nothing." and got[-1][1]["answer_source"] == "model"


def test_stream_that_breaks_still_ends_with_a_correct_answer(api, upstream):
    upstream.plan = {"tool": "get_account_balance", "customer": "Kestrel Foods"}
    upstream.mode = "die_midway"
    c = api(providers="local,simulated", local_base_url=upstream.url + "/v1")
    got = events(c.post("/v1/assist/stream", json={"question": BALANCE}, headers=auth()).text)
    kind, last = got[-1]
    assert [k for k, _ in got].count("delta") == 2 and kind == "done"
    assert last["answer_source"] == "template" and last["data"]["outstanding"] in last["answer"]


# --- operations

def test_every_outcome_is_audited(api):
    c = api()
    ok, refused = c.ask(BALANCE), c.ask("Raise a dispute for Dunmore Foods", "demo-tenant1-readonly")
    q = "SELECT tenant_id, tool, outcome FROM gateway.audit_log WHERE request_id = %s"
    assert sql(q, ok.headers["X-Request-ID"]) == [(1, "get_account_balance", "ok")]
    assert sql(q, refused.headers["X-Request-ID"]) == [(1, None, "forbidden")]


def test_health_and_metrics(api):
    c = api()
    c.ask(BALANCE)
    assert c.get("/healthz").status_code == c.get("/readyz").status_code == 200
    assert 'api_requests_total{route="/v1/assist",status="200"}' in c.get("/metrics").text


@pytest.mark.parametrize("body", [{}, {"question": "  "}, {"question": "x" * 501}])
def test_bad_input(api, body):
    assert api().post("/v1/assist", json=body, headers=auth()).status_code == 422
