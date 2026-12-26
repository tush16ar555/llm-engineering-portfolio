"""Chunk the PDFs, embed the chunks and load them into Qdrant. Embeddings are cached by content."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag import config  # noqa: E402
from rag.chunking import chunk_pages, pdf_pages  # noqa: E402
from rag.store import Store, embed_text  # noqa: E402


def cached_vectors(store, name, texts):
    cache = config.DATA / f"vectors-{name}.npz"
    known = {}
    if cache.exists():
        with np.load(cache) as z:
            known = dict(zip(z["keys"].tolist(), z["vectors"]))
    keys = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
    missing = [i for i, k in enumerate(keys) if k not in known]
    start = time.time()
    for at in range(0, len(missing), 64):
        batch = missing[at:at + 64]
        for i, v in zip(batch, store.embedder(name).documents([texts[i] for i in batch])):
            known[keys[i]] = v
        print(f"{name}: {at + len(batch)}/{len(missing)} new chunks, {time.time() - start:.0f}s", flush=True)
    vectors = np.stack([known[k] for k in keys])
    np.savez(cache, keys=np.array(keys), vectors=vectors)
    return vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedders", nargs="+", default=["minilm", "nomic"], choices=["nomic", "minilm"])
    args = parser.parse_args()
    chunks, pages = [], 0
    for d in config.DOCUMENTS.values():
        text = pdf_pages(config.DATA / "pdf" / d["file"])
        pages += len(text)
        chunks += chunk_pages(d["id"], text)
    (config.DATA / "chunks.jsonl").write_text("\n".join(json.dumps(c.as_dict(), ensure_ascii=False) for c in chunks))
    print(f"{pages} pages, {len(chunks)} chunks")
    store = Store()
    texts = [embed_text(c) for c in chunks]
    store.rebuild(chunks, {n: cached_vectors(store, n, texts) for n in args.embedders})
    print("indexed", store.client.count(config.COLLECTION).count)


if __name__ == "__main__":
    main()
