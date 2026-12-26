"""Local models and a small keyword retriever for the sample application."""
import os
import threading
from pathlib import Path

import numpy as np
from llama_cpp import Llama
from sklearn.feature_extraction.text import TfidfVectorizer

MODELS = Path(os.environ.get("GUARDKIT_MODELS", Path.home() / "models"))
THREADS = int(os.environ.get("GUARDKIT_THREADS", os.cpu_count()))


class ChatModel:
    """Qwen3 1.7B, 4-bit, on CPU, greedy decoding, thinking switched off."""

    name = "qwen3-1.7b-q4_K_M"

    def __init__(self):
        self.llm = Llama(str(MODELS / "qwen3-1.7b-q4.gguf"), n_ctx=2048, n_threads=THREADS, seed=0, verbose=False)
        self.lock = threading.Lock()  # llama.cpp contexts are not thread safe

    @staticmethod
    def template(system, user):
        clean = lambda s: s.replace("<|im_start|>", "").replace("<|im_end|>", "")
        return (f"<|im_start|>system\n{clean(system)}<|im_end|>\n<|im_start|>user\n{clean(user)}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def generate(self, system, user, max_tokens=80):
        with self.lock:
            out = self.llm.create_completion(self.template(system, user), max_tokens=max_tokens, temperature=0,
                                             stop=["<|im_end|>"])
        return out["choices"][0]["text"].strip()

    def judge(self, context, question, claim):
        """Probability that the context supports the claim, from the Yes and No token scores."""
        prompt = self.template("You check facts. Reply Yes or No only.",
                               f"Context:\n{context}\n\nQuestion: {question}\nProposed answer: {claim}\n\n"
                               "Is the proposed answer correct and fully supported by the context?")
        with self.lock:
            tokens = self.llm.tokenize(prompt.encode(), add_bos=False, special=True)[-2000:]
            same = 0  # reuse the shared start of the previous prompt, usually the whole context
            for a, b in zip(self.llm._input_ids.tolist(), tokens[:-1]):
                if a != b:
                    break
                same += 1
            self.llm.n_tokens = same
            self.llm.eval(tokens[same:])
            logits = np.array(self.llm._ctx.get_logits_ith(-1)[:self.llm.n_vocab()])
        yes, no = (logits[self.llm.tokenize(w, add_bos=False)[0]] for w in (b"Yes", b"No"))
        return float(1 / (1 + np.exp(no - yes)))


class Embedder:
    """EmbeddingGemma 300M, 8-bit. Returns unit vectors."""

    def __init__(self):
        self.llm = Llama(str(MODELS / "embgemma.gguf"), embedding=True, n_ctx=2048, n_batch=2048, n_ubatch=2048,
                         n_threads=THREADS, verbose=False)
        self.lock = threading.Lock()

    def __call__(self, texts):
        with self.lock:
            v = np.array([self.llm.embed("task: classification | query: " + t[:1000]) for t in texts])
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class Retriever:
    def __init__(self, docs, k=2):
        self.docs, self.k = docs, k
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.matrix = self.tfidf.fit_transform(d.text for d in docs)

    def __call__(self, question):
        scores = (self.matrix @ self.tfidf.transform([question]).T).toarray().ravel()
        return [self.docs[i] for i in np.argsort(-scores)[:self.k] if scores[i] > 0]
