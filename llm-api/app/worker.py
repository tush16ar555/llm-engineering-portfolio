"""Batch worker: python -m app.worker"""

import asyncio
import logging
import signal
import time
from dataclasses import asdict

import redis.asyncio as aioredis

from . import jobs
from .assistant import Assistant
from .config import Settings
from .db import Database
from .limits import Limits
from .providers import build_router

log = logging.getLogger("worker")


async def run_one(assistant: Assistant, limits: Limits, s: Settings) -> bool:
    item = await jobs.claim(assistant.db, s.job_lease_s, s.job_max_attempts)
    if item is None:
        return False
    start, result, error, res = time.perf_counter(), None, None, None
    try:
        # Batch answers are read-only: an unattended job must not propose changes.
        res = await assistant.ask(item["tenant_id"], ["read"], item["question"])
        result = asdict(res)
        await limits.spend(item["tenant_id"], res.tokens)
    except Exception as e:  # noqa: BLE001  recorded on the item and retried, so one bad item cannot stop the worker
        error = type(e).__name__
        log.warning("item %s/%s attempt %s: %s", item["job_id"], item["seq"], item["attempts"], error)
    await jobs.finish(assistant.db, item, result, error, s.job_max_attempts)
    await assistant.db.audit(f"job-{item['job_id']}-{item['seq']}", item["tenant_id"], None, error or "ok",
                             int((time.perf_counter() - start) * 1000),
                             res and res.tool, res and res.arguments, res and res.provider, res.tokens if res else 0)
    return True


async def main() -> None:
    logging.basicConfig(level=logging.INFO)
    s = Settings()
    db, redis, router = Database(s.database_url, s.db_pool_size), aioredis.from_url(s.redis_url), build_router(s)
    await db.open()
    stop = asyncio.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(sig, stop.set)
    assistant, limits = Assistant(db, redis, router, s), Limits(redis, s.daily_token_quota)

    async def loop() -> None:
        while not stop.is_set():
            try:
                busy = await run_one(assistant, limits, s)
            except Exception:  # database or Redis briefly unavailable
                log.exception("worker loop")
                busy = False
            if not busy:
                await asyncio.sleep(0.5)

    await asyncio.gather(*(loop() for _ in range(2)))
    await router.close()
    await redis.aclose()
    await db.close()


if __name__ == "__main__":
    asyncio.run(main())
