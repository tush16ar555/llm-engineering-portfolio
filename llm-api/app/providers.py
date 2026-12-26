"""Model providers behind one interface, with failover, circuit breaking and load shedding."""

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

import anthropic
import httpx

from .config import Settings
from .metrics import BREAKER_OPEN, FAILOVERS, LLM_INFLIGHT, LLM_SECONDS


class ProviderError(Exception):
    """This provider could not serve the request; another one might."""


class BadOutput(ProviderError):
    """The provider is up but this reply is unusable (cut off, refused). Does not count against its circuit."""


class AllProvidersFailed(Exception):
    pass


class Overloaded(Exception):
    pass


@dataclass
class Completion:
    text: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    simulated: bool = False

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class OpenAICompatProvider:
    """llama.cpp, vLLM, OpenAI, Mistral, Gemini's compatibility endpoint, and so on."""

    def __init__(self, name: str, base_url: str, model: str, api_key: str = "",
                 timeout_s: float = 45, extra_body: dict | None = None):
        self.name, self.model, self.extra = name, model, extra_body or {}
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = httpx.AsyncClient(base_url=base_url.rstrip("/"), headers=headers,
                                        timeout=httpx.Timeout(timeout_s, connect=3))

    def _body(self, system: str, user: str, schema: dict | None, max_tokens: int) -> dict:
        body = {"model": self.model, "max_tokens": max_tokens, "temperature": 0,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                **self.extra}
        if schema:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "reply", "strict": True, "schema": schema}}
        return body

    async def complete(self, system: str, user: str, schema: dict | None, max_tokens: int) -> Completion:
        try:
            r = await self.client.post("/chat/completions", json=self._body(system, user, schema, max_tokens))
            r.raise_for_status()
            d = r.json()
            choice, usage = d["choices"][0], d.get("usage") or {}
            if choice.get("finish_reason") not in ("stop", None):
                raise BadOutput(f"{self.name}: finish_reason={choice['finish_reason']}")
            return Completion(choice["message"]["content"] or "", self.name, self.model,
                              usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
        except httpx.HTTPStatusError as e:
            raise ProviderError(f"{self.name}: HTTP {e.response.status_code}") from e
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
            raise ProviderError(f"{self.name}: {type(e).__name__}") from e

    async def stream(self, system: str, user: str, max_tokens: int) -> AsyncIterator[str | Completion]:
        body = self._body(system, user, None, max_tokens) | {
            "stream": True, "stream_options": {"include_usage": True}}
        text, usage = "", {}
        try:
            async with self.client.stream("POST", "/chat/completions", json=body) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line.startswith("data:") or line == "data: [DONE]":
                        continue
                    d = json.loads(line[5:])
                    usage = d.get("usage") or usage
                    delta = (d["choices"][0]["delta"].get("content") if d.get("choices") else None)
                    if delta:
                        text += delta
                        yield delta
        except httpx.HTTPStatusError as e:
            raise ProviderError(f"{self.name}: HTTP {e.response.status_code}") from e
        except (httpx.HTTPError, KeyError, ValueError) as e:
            raise ProviderError(f"{self.name}: {type(e).__name__}") from e
        yield Completion(text, self.name, self.model,
                         usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))

    async def close(self) -> None:
        await self.client.aclose()


class AnthropicProvider:
    """Claude through the official SDK, with structured outputs and server-side refusal fallback."""

    MAX_TOKENS = 16_000  # thinking counts toward the cap, so the small per-call caps do not apply

    def __init__(self, api_key: str, model: str, base_url: str | None = None, timeout_s: float = 45):
        self.name, self.model = "anthropic", model
        self.client = anthropic.AsyncAnthropic(api_key=api_key, base_url=base_url,
                                               timeout=timeout_s, max_retries=1)

    def _args(self, system: str, user: str, schema: dict | None) -> dict:
        config: dict = {"effort": "low"}
        if schema:
            config["format"] = {"type": "json_schema", "schema": schema}
        return {"model": self.model, "max_tokens": self.MAX_TOKENS, "system": system,
                "messages": [{"role": "user", "content": user}], "output_config": config,
                "betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

    def _completion(self, message) -> Completion:
        if message.stop_reason != "end_turn":  # refusal, max_tokens, schema_enforcement_failed
            raise BadOutput(f"{self.name}: stop_reason={message.stop_reason}")
        text = "".join(b.text for b in message.content if b.type == "text")
        return Completion(text, self.name, message.model,
                          message.usage.input_tokens, message.usage.output_tokens)

    async def complete(self, system: str, user: str, schema: dict | None, max_tokens: int) -> Completion:
        try:
            return self._completion(await self.client.beta.messages.create(**self._args(system, user, schema)))
        except anthropic.APIStatusError as e:
            raise ProviderError(f"{self.name}: HTTP {e.status_code}") from e
        except anthropic.APIError as e:
            raise ProviderError(f"{self.name}: {type(e).__name__}") from e

    async def stream(self, system: str, user: str, max_tokens: int) -> AsyncIterator[str | Completion]:
        try:
            async with self.client.beta.messages.stream(**self._args(system, user, None)) as s:
                async for delta in s.text_stream:
                    yield delta
                final = await s.get_final_message()
        except anthropic.APIStatusError as e:
            raise ProviderError(f"{self.name}: HTTP {e.status_code}") from e
        except anthropic.APIError as e:
            raise ProviderError(f"{self.name}: {type(e).__name__}") from e
        yield self._completion(final)

    async def close(self) -> None:
        await self.client.close()


class SimulatedProvider:
    """NOT a language model. A keyword stand-in with a fixed delay, for tests and for load tests
    that measure the service around the model. Every response that used it says simulated=true."""

    name, model = "simulated", "keyword-stand-in"

    def __init__(self, latency_ms: int = 0):
        self.latency = latency_ms / 1000

    def _answer(self, user: str, schema: dict | None) -> str:
        if not schema:
            return "Simulated answer. The figures are in the data field."
        q = user.rsplit("Question:", 1)[-1].strip()
        inv = re.search(r"INV-\d{4}-\d{3}", q)
        name = re.search(r"(?:for|of|does|has) ((?:[A-Z][a-z]+ ?)+)", q)
        customer = name.group(1).strip() if name else ""
        month = re.search(r"\d{4}-\d{2}", q)
        if inv:
            call = {"tool": "get_invoice", "invoice_number": inv.group()}
        elif "dispute" in q.lower() and customer:
            call = {"tool": "open_service_request", "customer": customer,
                    "category": "billing_dispute", "summary": q}
        elif "change" in q.lower() and customer and month:
            call = {"tool": "explain_invoice_change", "customer": customer, "month": month.group()}
        elif "overdue" in q.lower():
            call = {"tool": "list_overdue_customers", "limit": 5}
        elif customer:
            call = {"tool": "get_account_balance", "customer": customer}
        else:
            call = {"tool": "unsupported", "reason": "not a billing question"}
        return json.dumps({"call": call})

    async def complete(self, system: str, user: str, schema: dict | None, max_tokens: int) -> Completion:
        await asyncio.sleep(self.latency)
        text = self._answer(user, schema)
        return Completion(text, self.name, self.model, len(user) // 4, len(text) // 4, simulated=True)

    async def stream(self, system: str, user: str, max_tokens: int) -> AsyncIterator[str | Completion]:
        done = await self.complete(system, user, None, max_tokens)
        for word in re.findall(r"\S+\s*", done.text):
            yield word
        yield done

    async def close(self) -> None:
        pass


class Breaker:
    def __init__(self, failures: int, reset_s: float):
        self.limit, self.reset_s, self.failures, self.opened_at = failures, reset_s, 0, None

    def allows(self) -> bool:
        if self.opened_at is None:
            return True
        if time.monotonic() - self.opened_at >= self.reset_s:
            self.opened_at = time.monotonic()  # half-open: one probe per reset period
            return True
        return False

    def record(self, ok: bool) -> None:
        if ok:
            self.failures, self.opened_at = 0, None
            return
        self.failures += 1
        if self.failures >= self.limit:
            self.opened_at = time.monotonic()


class Gate:
    """Bounded concurrency with a bounded queue. Beyond that, refuse at once instead of piling up."""

    def __init__(self, concurrency: int, queue: int, timeout_s: float):
        self.sem, self.max_queue, self.timeout_s, self.waiting = asyncio.Semaphore(concurrency), queue, timeout_s, 0

    @asynccontextmanager
    async def slot(self):
        if self.sem.locked():
            if self.waiting >= self.max_queue:
                raise Overloaded
            self.waiting += 1
            try:
                await asyncio.wait_for(self.sem.acquire(), self.timeout_s)
            except TimeoutError:
                raise Overloaded from None
            finally:
                self.waiting -= 1
        else:
            await self.sem.acquire()
        LLM_INFLIGHT.inc()
        try:
            yield
        finally:
            LLM_INFLIGHT.dec()
            self.sem.release()


class Router:
    def __init__(self, providers: list, settings: Settings):
        self.providers = providers
        self.breakers = {p.name: Breaker(settings.breaker_failures, settings.breaker_reset_s) for p in providers}
        self.gate = Gate(settings.llm_max_concurrency, settings.llm_max_queue, settings.llm_queue_timeout_s)

    @property
    def primary_model(self) -> str:
        return f"{self.providers[0].name}:{self.providers[0].model}"

    def _record(self, name: str, ok: bool) -> None:
        self.breakers[name].record(ok)
        BREAKER_OPEN.labels(name).set(self.breakers[name].opened_at is not None)

    async def complete(self, system: str, user: str, schema: dict | None = None, max_tokens: int = 300) -> Completion:
        errors = []
        async with self.gate.slot():
            for p in self.providers:
                if not self.breakers[p.name].allows():
                    errors.append(f"{p.name}: circuit open")
                    continue
                start = time.perf_counter()
                try:
                    done = await p.complete(system, user, schema, max_tokens)
                except ProviderError as e:
                    self._record(p.name, isinstance(e, BadOutput))
                    FAILOVERS.labels(p.name).inc()
                    errors.append(str(e))
                    continue
                self._record(p.name, True)
                LLM_SECONDS.labels(p.name).observe(time.perf_counter() - start)
                return done
        raise AllProvidersFailed("; ".join(errors))

    async def stream(self, system: str, user: str, max_tokens: int = 300) -> AsyncIterator[str | Completion]:
        """Fails over only before the first token: text already sent cannot be taken back."""
        errors = []
        async with self.gate.slot():
            for p in self.providers:
                if not self.breakers[p.name].allows():
                    errors.append(f"{p.name}: circuit open")
                    continue
                started = False
                try:
                    async for part in p.stream(system, user, max_tokens):
                        started = True
                        yield part
                    self._record(p.name, True)
                    return
                except ProviderError as e:
                    self._record(p.name, isinstance(e, BadOutput))
                    FAILOVERS.labels(p.name).inc()
                    errors.append(str(e))
                    if started:
                        break
        raise AllProvidersFailed("; ".join(errors))

    async def close(self) -> None:
        for p in self.providers:
            await p.close()


def build_router(s: Settings) -> Router:
    made = []
    for name in (n.strip() for n in s.providers.split(",")):
        match name:
            case "local":
                made.append(OpenAICompatProvider(
                    "local", s.local_base_url, s.local_model, timeout_s=s.llm_timeout_s,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True}))
            case "openai":
                if not (s.openai_api_key and s.openai_model):
                    raise ValueError("provider 'openai' needs OPENAI_API_KEY and OPENAI_MODEL")
                made.append(OpenAICompatProvider("openai", s.openai_base_url, s.openai_model,
                                                 s.openai_api_key, s.llm_timeout_s))
            case "anthropic":
                if not s.anthropic_api_key:
                    raise ValueError("provider 'anthropic' needs ANTHROPIC_API_KEY")
                made.append(AnthropicProvider(s.anthropic_api_key, s.anthropic_model,
                                              s.anthropic_base_url, s.llm_timeout_s))
            case "simulated":
                made.append(SimulatedProvider(s.simulated_latency_ms))
            case _:
                raise ValueError(f"unknown provider {name!r}")
    return Router(made, s)
