import hashlib
import json
from contextlib import asynccontextmanager

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool


class Database:
    def __init__(self, url: str, size: int):
        self.pool = AsyncConnectionPool(url, min_size=1, max_size=size, open=False, timeout=5,
                                        kwargs={"row_factory": dict_row})

    async def open(self) -> None:
        await self.pool.open(wait=True, timeout=30)

    async def close(self) -> None:
        await self.pool.close()

    @asynccontextmanager
    async def tenant(self, tenant_id: int):
        """A transaction that can only see this tenant's rows. The setting ends with the transaction,
        so it cannot leak to the next user of a pooled connection."""
        async with self.pool.connection() as conn, conn.transaction():
            await conn.execute("SELECT set_config('app.tenant_id', %s, true)", (str(tenant_id),))
            yield conn

    async def find_key(self, key: str) -> dict | None:
        digest = hashlib.sha256(key.encode()).hexdigest()
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT id, tenant_id, scopes, rpm FROM gateway.api_keys WHERE key_sha256 = %s AND active", (digest,))
            return await cur.fetchone()

    async def audit(self, request_id: str, tenant_id: int, key_id: int | None, outcome: str, latency_ms: int,
                    tool: str | None = None, arguments: dict | None = None,
                    provider: str | None = None, tokens: int = 0) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                """INSERT INTO gateway.audit_log
                   (request_id, tenant_id, api_key_id, tool, arguments, outcome, provider, tokens, latency_ms)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                (request_id, tenant_id, key_id, tool, json.dumps(arguments) if arguments is not None else None,
                 outcome, provider, tokens, latency_ms))
