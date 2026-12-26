"""Run models x strategies on one task. Finished calls are kept, so a run resumes.

    python -m promptbench.run --model llama-3.2-3b --task banking --split test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from .banking import Banking
from .billing import Billing
from .providers import MissingKey, build

ROOT = Path(__file__).resolve().parent.parent
TASKS = {"banking": Banking, "billing": Billing}


def load_models() -> dict:
    return yaml.safe_load((ROOT / "models.yaml").read_text())["models"]


def run(model_name: str, client, task, strategies, split: str, out_dir: Path, workers: int, limit=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{task.name}__{model_name}.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            done.add((row["strategy"], row["id"], row["prompt_sha"]))
    items = task.splits[split][:limit]
    with path.open("a") as handle, ThreadPoolExecutor(workers) as pool:
        for strategy in strategies:
            jobs = []
            for item in items:
                system, user, max_tokens = task.prompt(strategy, item)
                sha = hashlib.sha256(f"{system}\0{user}\0{max_tokens}".encode()).hexdigest()[:12]
                if (strategy, item["id"], sha) not in done:
                    jobs.append((item, sha, system, user, max_tokens))

            def call(job):
                item, sha, system, user, max_tokens = job
                return item, sha, client.complete(system, user, max_tokens)

            started, hits = time.time(), 0
            for item, sha, reply in pool.map(call, jobs):
                score = task.score(strategy, item, reply.text)
                hits += score["correct"]
                row = {"model": model_name, "task": task.name, "strategy": strategy, "id": item["id"],
                       "prompt_sha": sha, **score, **reply.as_dict()}
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
            if jobs:
                print(f"{model_name} {task.name}/{split} {strategy}: {hits}/{len(jobs)} correct, "
                      f"{time.time() - started:.0f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    models = load_models()
    parser.add_argument("--model", required=True, choices=models)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--strategies", nargs="*")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    task = TASKS[args.task]()
    unknown = set(args.strategies or []) - set(task.strategies)
    if unknown:
        parser.error(f"unknown strategies {sorted(unknown)}; choose from {task.strategies}")
    try:
        client = build(models[args.model])
    except MissingKey as error:
        parser.exit(2, f"{error}\n")
    run(args.model, client, task, args.strategies or task.strategies, args.split,
        ROOT / "results" / args.split, args.workers, args.limit)


if __name__ == "__main__":
    main()
