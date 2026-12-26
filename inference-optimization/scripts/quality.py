"""Multiple-choice accuracy on ARC-Easy through llama-server.

usage: python quality.py <llama-server> <model.gguf> <ARC-Easy-Test.jsonl> <out.json> [n] [port] [threads]
The answer is the option letter with the highest first-token probability. Per-question
results are saved so that two models can be compared on the same questions.
"""
import concurrent.futures
import json
import random
import sys
import urllib.request

import server


def ask(port, item):
    q = item["question"]
    labels = [c["label"] for c in q["choices"]]
    options = "\n".join(f"{c['label']}. {c['text']}" for c in q["choices"])
    body = {"messages": [
        {"role": "system", "content": "Answer the multiple choice question with the letter or number of the correct option only."},
        {"role": "user", "content": f"{q['stem']}\n{options}\nAnswer:"}],
        "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 20}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        top = json.load(r)["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    # top_logprobs is sorted; the first entry that is a valid label wins.
    choice = next((t["token"].strip() for t in top if t["token"].strip() in labels), None)
    return {"id": item["id"], "choice": choice, "correct": choice == item["answerKey"]}


def main(binary, model, data, out, n="1000", port="8098", threads="4"):
    with open(data) as f:
        items = [json.loads(line) for line in f]
    random.Random(0).shuffle(items)
    items = items[:int(n)]
    args = ["-m", model, "-t", threads, "-np", "4", "-c", "4096", "--device", "none"]
    with server.running(binary, args, int(port), out + ".log"):
        with concurrent.futures.ThreadPoolExecutor(4) as ex:
            rows = list(ex.map(lambda i: ask(int(port), i), items))
    accuracy = sum(r["correct"] for r in rows) / len(rows)
    with open(out, "w") as f:
        json.dump({"model": model, "n": len(rows), "accuracy": accuracy, "rows": rows}, f)
    print(model, len(rows), f"accuracy {accuracy:.4f}", "unparsed", sum(r["choice"] is None for r in rows))


if __name__ == "__main__":
    main(*sys.argv[1:])
