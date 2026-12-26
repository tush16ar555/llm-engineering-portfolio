"""Per-key request rate and per-tenant daily token quota, shared by all replicas through Redis."""

import datetime as dt

import redis.asyncio as aioredis

# Token bucket. Uses Redis's clock so replicas cannot disagree. Returns 0 if allowed, else ms to wait.
BUCKET = """
local rate, burst = tonumber(ARGV[1]) / 60000, tonumber(ARGV[2])
local t = redis.call('TIME')
local now = t[1] * 1000 + math.floor(t[2] / 1000)
local s = redis.call('HMGET', KEYS[1], 'tokens', 'at')
local tokens = math.min(burst, (tonumber(s[1]) or burst) + (now - (tonumber(s[2]) or now)) * rate)
local wait = 0
if tokens >= 1 then tokens = tokens - 1 else wait = math.ceil((1 - tokens) / rate) end
redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'at', now)
redis.call('PEXPIRE', KEYS[1], math.ceil(burst / rate) + 1000)
return wait
"""


class Limits:
    def __init__(self, redis: aioredis.Redis, daily_tokens: int):
        self.redis, self.daily_tokens = redis, daily_tokens
        self.bucket = redis.register_script(BUCKET)

    async def wait_ms(self, key_id: int, rpm: int) -> int:
        return int(await self.bucket(keys=[f"rate:{key_id}"], args=[rpm, max(1, rpm // 6)]))

    @staticmethod
    def _day(tenant: int) -> str:
        return f"tokens:{tenant}:{dt.datetime.now(dt.UTC):%Y%m%d}"

    async def over_quota(self, tenant: int) -> bool:
        return int(await self.redis.get(self._day(tenant)) or 0) >= self.daily_tokens

    async def spend(self, tenant: int, tokens: int) -> None:
        if tokens:
            async with self.redis.pipeline() as p:
                await p.incrby(self._day(tenant), tokens).expire(self._day(tenant), 172_800).execute()
