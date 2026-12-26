"""Thin wrapper over llama.cpp. Anything with chat() / p_yes() / embed() can stand in for it."""
from __future__ import annotations
import re, threading, time
import numpy as np

class LocalModel:
    def __init__(self, path: str, name: str, threads: int = 4, n_ctx: int = 2048, embedding: bool = False):
        from llama_cpp import Llama
        self.name, self._lock = name, threading.Lock()
        self._llm = Llama(path, n_ctx=n_ctx, n_threads=threads, n_threads_batch=threads, verbose=False,
                          seed=0, embedding=embedding)

    def chat(self, system: str, user: str, max_tokens: int = 80) -> dict:
        with self._lock:
            t = time.perf_counter()
            r = self._llm.create_chat_completion([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                                 max_tokens=max_tokens, temperature=0.0)
        text = re.sub(r"<think>.*?</think>", "", r["choices"][0]["message"]["content"], flags=re.S).strip()
        return dict(text=text, finish_reason=r["choices"][0]["finish_reason"], input_tokens=r["usage"]["prompt_tokens"],
                    output_tokens=r["usage"]["completion_tokens"], seconds=time.perf_counter() - t)

    def p_yes(self, prompt: str) -> float:
        """Probability of "Yes" against "No" as the next token, in ChatML with thinking switched off."""
        m = self._llm
        text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        if "qwen3" in self.name:
            text += "<think>\n\n</think>\n\n"
        with self._lock:
            ids = m.tokenize(text.encode(), add_bos=False, special=True)
            seen, n = list(m._input_ids), 0
            while n < min(len(seen), len(ids) - 1) and seen[n] == ids[n]:
                n += 1
            m.n_tokens = n                         # reuse the cached prefix, evaluate only the rest
            m.eval(ids[n:])
            logits = np.ctypeslib.as_array(m._ctx.get_logits_ith(-1), shape=(m.n_vocab(),))
            yes, no = (max(float(logits[m.tokenize(w.encode(), add_bos=False)[0]]) for w in ws)
                       for ws in (("Yes", "yes", " Yes"), ("No", "no", " No")))
        return float(1 / (1 + np.exp(np.clip(no - yes, -50, 50))))

    def embed(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            v = np.array([self._llm.create_embedding(t)["data"][0]["embedding"] for t in texts], dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)
