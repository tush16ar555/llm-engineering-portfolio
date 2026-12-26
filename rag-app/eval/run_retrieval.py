"""Compare retrievers on the labelled questions: hit rate at 1, 4, 6 and 10, MRR at 10, and query latency."""
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HERE, has_evidence, load_questions  # noqa: E402
from rag.store import MODES, Store  # noqa: E402


def main():
    store = Store()
    store.embedder("nomic"), store.embedder("minilm")
    questions = [q for q in load_questions() if q["doc"]]
    report, ranks = {}, {}
    for mode in MODES:
        store.search("warm up", 10, mode)
        times = []
        ranks[mode] = {}
        for q in questions:
            start = time.perf_counter()
            hits = store.search(q["question"], 10, mode)
            times.append((time.perf_counter() - start) * 1000)
            ranks[mode][q["id"]] = next((i for i, h in enumerate(hits, 1) if has_evidence(q, h)), None)
        report[mode] = {"p50_ms": round(statistics.median(times), 1)}
        for split in ("dev", "test"):
            r = [ranks[mode][q["id"]] for q in questions if q["split"] == split]
            report[mode][split] = {"n": len(r),
                                   **{f"hit@{k}": round(sum(x is not None and x <= k for x in r) / len(r), 3) for k in (1, 4, 6, 10)},
                                   "mrr@10": round(sum(1 / x for x in r if x) / len(r), 3)}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "retrieval.json").write_text(json.dumps({"summary": report, "first_relevant_rank": ranks}, indent=1))
    print("| Retriever | Split | hit@1 | hit@4 | hit@6 | hit@10 | MRR@10 | p50 ms |\n|---|---|---|---|---|---|---|---|")
    for split in ("dev", "test"):
        for mode, r in report.items():
            s = r[split]
            print(f"| {mode} | {split} | {s['hit@1']:.3f} | {s['hit@4']:.3f} | {s['hit@6']:.3f} | {s['hit@10']:.3f} | {s['mrr@10']:.3f} | {r['p50_ms']} |")


if __name__ == "__main__":
    main()
