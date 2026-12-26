import asyncio

import redis.asyncio as aioredis

from app import jobs
from app.assistant import Assistant
from app.db import Database
from app.limits import Limits
from app.providers import build_router
from app.worker import run_one

from .conftest import auth
from .test_api import BALANCE, sql


def with_worker(s, fn):
    async def go():
        db, redis, router = Database(s.database_url, 5), aioredis.from_url(s.redis_url), build_router(s)
        await db.open()
        try:
            return await fn(Assistant(db, redis, router, s), Limits(redis, s.daily_token_quota))
        finally:
            await router.close()
            await redis.aclose()
            await db.close()
    return asyncio.run(go())


def submit(c, questions, key=None, who="demo-tenant1-full"):
    headers = auth(who) | ({"Idempotency-Key": key} if key else {})
    return c.post("/v1/jobs", json={"questions": questions}, headers=headers)


def test_job_runs_and_is_private_to_its_tenant(api, settings):
    sql("DELETE FROM gateway.job_items")
    c = api()
    job = submit(c, [BALANCE, "Raise a dispute for Dunmore Foods"])
    assert job.status_code == 202
    url = job.headers["Location"]
    assert c.get(url, headers=auth()).json()["status"] == "running"
    s = settings(job_max_attempts=1)

    async def drain(assistant, limits):
        # Four workers compete for two items; each item must run once.
        async def loop():
            while await run_one(assistant, limits, s):
                pass
        await asyncio.gather(*(loop() for _ in range(4)))
    with_worker(s, drain)
    done = c.get(url, headers=auth()).json()
    assert [(i["status"], i["attempts"], i["error"]) for i in done["items"]] == [
        ("done", 1, None), ("failed", 1, "NotAllowed")]  # unattended jobs cannot propose changes
    assert done["items"][0]["result"]["tool"] == "get_account_balance"
    assert c.get(url, headers=auth("demo-tenant2-full")).status_code == 404


def test_idempotency_key(api):
    sql("DELETE FROM gateway.job_items")
    sql("DELETE FROM gateway.jobs")
    c = api()
    a, b = submit(c, [BALANCE], "k1").json(), submit(c, [BALANCE], "k1").json()
    assert a["id"] == b["id"] and (a["created"], b["created"]) == (True, False)
    assert submit(c, ["a different question"], "k1").status_code == 409
    assert submit(c, [BALANCE], "k1", "demo-tenant2-full").json()["id"] != a["id"]


def test_crashed_workers_item_is_taken_over_and_its_late_write_ignored(api, settings):
    sql("DELETE FROM gateway.job_items")
    c = api()
    url = submit(c, [BALANCE]).headers["Location"]
    s = settings()

    async def go(assistant, limits):
        lost = await jobs.claim(assistant.db, 120, 3)
        assert await jobs.claim(assistant.db, 120, 3) is None  # leased
        sql("UPDATE gateway.job_items SET lease_until = now() - interval '1 second'")
        assert await run_one(assistant, limits, s)
        await jobs.finish(assistant.db, lost, {"answer": "late"}, None, 3)
    with_worker(s, go)
    [item] = c.get(url, headers=auth()).json()["items"]
    assert (item["status"], item["attempts"]) == ("done", 2) and item["result"]["answer"] != "late"
