"""Dense embedders (local, CPU) and the BM25 sparse encoder."""
import math
import re
import zlib
from collections import Counter

import numpy as np

from .config import MODELS, THREADS


class Nomic:
    """nomic-embed-text-v1.5, 768 dimensions, run by llama.cpp."""
    name, dim = "nomic", 768

    def __init__(self):
        from llama_cpp import Llama
        self.llm = Llama(str(MODELS / "nomic.gguf"), embedding=True, n_ctx=2048, n_batch=2048,
                         n_ubatch=2048, n_threads=THREADS, n_threads_batch=THREADS, verbose=False)

    def _embed(self, text):
        v = np.asarray(self.llm.embed(text, truncate=True), dtype=np.float32)
        return v / np.linalg.norm(v)

    def documents(self, texts):
        return np.stack([self._embed("search_document: " + t) for t in texts])

    def query(self, text):
        return self._embed("search_query: " + text)


class MiniLM:
    """all-MiniLM-L6-v2, 384 dimensions, ONNX. Reads at most 256 tokens of each text."""
    name, dim = "minilm", 384

    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Padding, Tokenizer, Truncation
        folder = MODELS / "minilm"
        tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        tokenizer.truncation = Truncation(max_length=256)
        tokenizer.padding = Padding(pad_id=0, pad_token="[PAD]")
        self.tok = tokenizer.compile()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = THREADS
        self.session = ort.InferenceSession(str(folder / "model.onnx"), opts, providers=["CPUExecutionProvider"])

    def documents(self, texts, batch=32):
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok.encode_batch(list(texts[i:i + batch]))
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            hidden = self.session.run(None, {"input_ids": ids, "attention_mask": mask,
                                             "token_type_ids": np.zeros_like(ids)})[0]
            pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            out.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
        return np.concatenate(out).astype(np.float32)

    def query(self, text):
        return self.documents([text])[0]


EMBEDDERS = {"nomic": Nomic, "minilm": MiniLM}

STOP = set("a an and are as at be been by for from has have if in into is it its may of on or shall such "
           "that the their there these this to was were which will with what when who how does do can "
           "must much many long".split())


def terms(text: str) -> list[str]:
    out = []
    for t in re.findall(r"[a-z]+|\d+(?:\.\d+)*", text.lower()):
        if t in STOP:
            continue
        if len(t) > 4 and t.endswith("ies"):
            t = t[:-3] + "y"
        elif len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


def term_id(term: str) -> int:
    return zlib.crc32(term.encode())


def bm25_document(text: str, average_length: float, k1=1.2, b=0.75) -> tuple[list[int], list[float]]:
    """Term weights without IDF; Qdrant applies IDF at query time (Modifier.IDF)."""
    counts = Counter(terms(text))
    norm = k1 * (1 - b + b * sum(counts.values()) / average_length)
    weights = {term_id(t): c * (k1 + 1) / (c + norm) for t, c in counts.items()}
    assert all(math.isfinite(v) for v in weights.values())
    return list(weights), list(weights.values())


def bm25_query(text: str) -> tuple[list[int], list[float]]:
    ids = sorted({term_id(t) for t in terms(text)})
    return ids, [1.0] * len(ids)
