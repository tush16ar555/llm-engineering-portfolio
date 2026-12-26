"""Model adapters.

Every adapter turns (system, user, max_tokens) into a `Reply`. Local open models
and most hosted providers speak the OpenAI chat-completions format, so one class
covers llama.cpp, OpenAI, Gemini and Mistral. Claude uses Anthropic's own SDK.
Adding a hosted model is a config entry in models.yaml plus an API key in the
environment.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass


@dataclass
class Reply:
    text: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    stop: str

    def as_dict(self) -> dict:
        return asdict(self)


class MissingKey(RuntimeError):
    """The API key a hosted model needs is not set."""


class OpenAICompatible:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.url = cfg["base_url"].rstrip("/") + "/chat/completions"
        self.key = None
        if cfg.get("key_env"):
            self.key = os.environ.get(cfg["key_env"])
            if not self.key:
                raise MissingKey(f"set {cfg['key_env']} to run {cfg['model']}")

    def complete(self, system: str, user: str, max_tokens: int) -> Reply:
        body = {
            "model": self.cfg["model"],
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            # Reasoning models spend output tokens before answering, so hosted
            # entries can set a floor with min_output_tokens.
            self.cfg.get("max_tokens_param", "max_tokens"): max(
                max_tokens, self.cfg.get("min_output_tokens", 0)
            ),
            **self.cfg.get("params", {}),
        }
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        started = time.perf_counter()
        data = self._post(body, headers)
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        return Reply(
            text=choice["message"].get("content") or "",
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            seconds=time.perf_counter() - started,
            stop=choice.get("finish_reason") or "",
        )

    def _post(self, body: dict, headers: dict, attempts: int = 4) -> dict:
        payload = json.dumps(body).encode()
        for attempt in range(attempts):
            try:
                request = urllib.request.Request(self.url, payload, headers)
                with urllib.request.urlopen(request, timeout=600) as response:
                    return json.load(response)
            except urllib.error.HTTPError as error:
                retryable = error.code == 429 or error.code >= 500
                if not retryable or attempt == attempts - 1:
                    detail = error.read().decode(errors="replace")[:500]
                    raise RuntimeError(f"HTTP {error.code}: {detail}") from error
            except urllib.error.URLError:
                if attempt == attempts - 1:
                    raise
            time.sleep(2**attempt)
        raise AssertionError("unreachable")


class Anthropic:
    """Claude through the official SDK (`pip install anthropic`).

    Refusals are recorded as the model's answer. Server-side fallbacks are left
    off on purpose: they would let another model answer under this one's name.
    """

    def __init__(self, cfg: dict):
        if not os.environ.get(cfg["key_env"]):
            raise MissingKey(f"set {cfg['key_env']} to run {cfg['model']}")
        import anthropic

        self.cfg = cfg
        self.client = anthropic.Anthropic()

    def complete(self, system: str, user: str, max_tokens: int) -> Reply:
        started = time.perf_counter()
        response = self.client.messages.create(
            model=self.cfg["model"],
            max_tokens=max(max_tokens, self.cfg.get("min_output_tokens", 0)),
            system=system,
            messages=[{"role": "user", "content": user}],
            **self.cfg.get("params", {}),
        )
        return Reply(
            text="".join(b.text for b in response.content if b.type == "text"),
            prompt_tokens=response.usage.input_tokens,
            completion_tokens=response.usage.output_tokens,
            seconds=time.perf_counter() - started,
            stop=response.stop_reason or "",
        )


PROVIDERS = {"openai_compatible": OpenAICompatible, "anthropic": Anthropic}


def build(cfg: dict):
    return PROVIDERS[cfg["provider"]](cfg)
