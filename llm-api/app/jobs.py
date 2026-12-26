"""Durable batch questions. PostgreSQL is the queue: SKIP LOCKED lets any number of workers share it,
and an expired lease returns a crashed worker's item to the queue."""

import hashlib
import json
import uuid

from .db import Database


class IdempotencyConflict(Exception):
    pass


async def create(db: Database, tenant: int, questions: list[str], idem_key: str | None) -> tuple[uuid.UUID, bool]:
    digest = hashlib.sha256(json.dumps(questions).encode()).hexdigest()
    async with db.pool.connection() as conn, conn.transaction():
        row = await (await conn.execute(
            """INSERT INTO gateway.jobs (id, tenant_id, idempotency_key, request_sha256) VALUES (%s,%s,%s,%s)
               ON CONFLICT (tenant_id, idempotency_key) DO NOTHING RETURNING id""",
            (uuid.uuid4(), tenant, idem_key, digest))).fetchone()
        if row is None:
            old = await (await conn.execute(
                "SELECT id, request_sha256 FROM gateway.jobs WHERE tenant_id = %s AND idempotency_key = %s",
                (tenant, idem_key))).fetchone()
            if old["request_sha256"] != digest:
                raise IdempotencyConflict
            return old["id"], False
        async with conn.cursor() as cur:
            await cur.executemany(
                "INSERT INTO gateway.job_items (job_id, seq, tenant_id, question) VALUES (%s,%s,%s,%s)",
                [(row["id"], i, tenant, q) for i, q in enumerate(questions)])
        return row["id"], True


async def get(db: Database, tenant: int, job_id: uuid.UUID) -> dict | None:
    async with db.pool.connection() as conn:
        items = await (await conn.execute(
            """SELECT seq, question, status, attempts, result, error FROM gateway.job_items
               WHERE job_id = %s AND tenant_id = %s ORDER BY seq""", (job_id, tenant))).fetchall()
    if not items:
        return None
    states = {i["status"] for i in items}
    status = "running" if states & {"queued", "running"} else "failed" if states == {"failed"} else "done"
    return {"id": job_id, "status": status, "items": items}


async def claim(db: Database, lease_s: int, max_attempts: int) -> dict | None:
    async with db.pool.connection() as conn, conn.transaction():
        await conn.execute("""UPDATE gateway.job_items SET status = 'failed', error = 'worker lost'
                              WHERE status = 'running' AND lease_until < now() AND attempts >= %s""", (max_attempts,))
        return await (await conn.execute(
            """UPDATE gateway.job_items SET status = 'running', attempts = attempts + 1,
                      lease_until = now() + make_interval(secs => %s)
               WHERE (job_id, seq) = (
                 SELECT job_id, seq FROM gateway.job_items
                 WHERE (status = 'queued' AND coalesce(lease_until, now()) <= now())
                    OR (status = 'running' AND lease_until < now())
                 ORDER BY job_id, seq LIMIT 1 FOR UPDATE SKIP LOCKED)
               RETURNING job_id, seq, tenant_id, question, attempts""", (lease_s,))).fetchone()


async def finish(db: Database, item: dict, result: dict | None, error: str | None, max_attempts: int) -> None:
    """The attempts check drops a late write from a worker whose lease was taken over."""
    if error is None:
        status = "done"
    else:
        status = "failed" if item["attempts"] >= max_attempts else "queued"
    async with db.pool.connection() as conn:
        await conn.execute(
            """UPDATE gateway.job_items SET status = %s, result = %s, error = %s,
                      lease_until = CASE WHEN %s = 'queued' THEN now() + make_interval(secs => %s) END
               WHERE job_id = %s AND seq = %s AND attempts = %s AND status = 'running'""",
            (status, json.dumps(result) if result else None, error, status, 2 ** item["attempts"],
             item["job_id"], item["seq"], item["attempts"]))
