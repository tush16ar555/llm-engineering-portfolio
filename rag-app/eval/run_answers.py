"""Run the full pipeline on the test questions and score the answers. Results are saved after every
question, so an interrupted run resumes. About 30 seconds per question on 4 CPU cores."""
import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HERE, has_evidence, load_questions, squash  # noqa: E402
from rag import config  # noqa: E402
from rag.generate import Generator, check_answer  # noqa: E402
from rag.store import Store  # noqa: E402


def score(q, hits, answer):
    check = check_answer(answer, hits)
    row = {"id": q["id"], "question": q["question"], "answer": answer, "check": check,
           "pages": [f"{h['doc']}:{h['page_start']}" for h in hits]}
    if q["doc"]:
        row["retrieved"] = any(has_evidence(q, h) for h in hits)
        row["facts_ok"] = check["found"] and all(re.search(f, squash(answer)) for f in q["facts"])
        row["cites_evidence"] = any(has_evidence(q, hits[n - 1]) for n in check["citations"])
    return row


def summarise(rows):
    a = [r for r in rows if "facts_ok" in r]
    u = [r for r in rows if "facts_ok" not in r]
    found = [r for r in a if r["check"]["found"]]
    share = lambda xs, n: f"{sum(xs)}/{n}"  # noqa: E731
    return {
        "answerable": len(a), "unanswerable": len(u),
        "facts_correct": share([r["facts_ok"] for r in a], len(a)),
        "facts_correct_when_retrieved": share([r["facts_ok"] for r in a if r["retrieved"]], sum(r["retrieved"] for r in a)),
        "evidence_retrieved": share([r["retrieved"] for r in a], len(a)),
        "declined_although_answerable": share([not r["check"]["found"] for r in a], len(a)),
        "answers_citing_labelled_passage": share([r["cites_evidence"] for r in found], len(found)),
        "answers_with_no_or_invalid_citation": share([not r["check"]["citations"] or bool(r["check"]["invalid_citations"]) for r in found], len(found)),
        "unanswerable_declined": share([not r["check"]["found"] for r in u], len(u)),
        "median_seconds_per_answer": round(statistics.median(r["seconds"] for r in rows), 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", default="answers.json")
    args = parser.parse_args()
    out = HERE / "results" / args.out
    settings = {"retriever": config.RETRIEVER, "top_k": config.TOP_K, "split": args.split}
    rows = []
    if out.exists() and (saved := json.loads(out.read_text()))["settings"] == settings:
        rows = saved["rows"]
    done = {r["id"] for r in rows}
    store, generator = Store(), Generator()
    for q in load_questions(args.split):
        if q["id"] in done:
            continue
        start = time.perf_counter()
        hits = store.search(q["question"])
        answer = generator.answer(q["question"], hits)
        rows.append({**score(q, hits, answer), "seconds": round(time.perf_counter() - start, 1)})
        out.write_text(json.dumps({"settings": settings, "summary": summarise(rows), "rows": rows}, indent=1, ensure_ascii=False))
        print(q["id"], rows[-1].get("facts_ok"), answer[:110].replace("\n", " "), flush=True)
    print(json.dumps(summarise(rows), indent=1))


if __name__ == "__main__":
    main()
