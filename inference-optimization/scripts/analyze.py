"""Turn raw results into results/summary.json and results/summary.md.

usage: python analyze.py results
Figures are medians over repeats with the full range next to them. The machine is a shared
virtual CPU, so the range matters. Speedups are medians of the per-repeat ratios.
"""
import collections
import glob
import json
import os
import re
import statistics
import sys

import metrics


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def spread(values, digits=1):
    return f"{statistics.median(values):.{digits}f} ({min(values):.{digits}f} to {max(values):.{digits}f})"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


def load_table(rows, concurrency, reference):
    by = collections.defaultdict(dict)
    for r in rows:
        if r["concurrency"] == concurrency:
            by[r["config"]][r["repeat"]] = r
    ref, out, raw = by[reference], [], {}
    for name, reps in by.items():
        col = lambda k: [r[k] for r in reps.values()]
        ratio = [reps[i]["output_tok_s"] / ref[i]["output_tok_s"] for i in reps if i in ref]
        out.append([name, spread(col("output_tok_s")), f"{statistics.median(ratio):.2f}x",
                    spread(col("ttft_p50_s"), 2), spread(col("ttft_p95_s"), 2),
                    spread(col("tpot_p50_ms"), 0), spread(col("e2e_p95_s")), f"{max(col('peak_rss_mib')):.0f}"])
        raw[name] = {"repeats": len(reps), "speedup_median": statistics.median(ratio),
                     "speedup_min": min(ratio), "speedup_max": max(ratio),
                     **{k: statistics.median(col(k)) for k in
                        ("output_tok_s", "ttft_p50_s", "ttft_p95_s", "tpot_p50_ms", "e2e_p95_s", "peak_rss_mib")}}
        if "draft_acceptance" in next(iter(reps.values())):
            raw[name]["draft_acceptance"] = statistics.median(col("draft_acceptance"))
    head = ["Setup", "Output tok/s", f"vs {reference}", "First token p50, s", "First token p95, s",
            "Per token p50, ms", "Full answer p95, s", "Peak memory, MiB"]
    return table(head, out), raw


def quality(folder):
    arc = {}
    for path in glob.glob(os.path.join(folder, "arc-*.json")):
        with open(path) as f:
            arc[os.path.basename(path)[4:-5]] = json.load(f)
    base = {r["id"]: r["correct"] for r in arc["f16"]["rows"]}
    rows, raw = [], {}
    for q in ("f16", "q8_0", "q4_k_m", "q4_0"):
        lost = sum(base[r["id"]] and not r["correct"] for r in arc[q]["rows"])
        gained = sum(r["correct"] and not base[r["id"]] for r in arc[q]["rows"])
        item = {"arc_easy_accuracy": arc[q]["accuracy"], "n": arc[q]["n"], "lost": lost, "gained": gained,
                "p_value": metrics.mcnemar_exact(lost, gained)}
        if q != "f16":
            with open(os.path.join(folder, f"kld-{q}.log")) as f:
                log = f.read()
            item["ppl_ratio"] = float(re.search(r"Mean PPL\(Q\)/PPL\(base\) +: +([\d.]+)", log)[1])
            item["same_top_token_pct"] = float(re.search(r"Same top p: +([\d.]+)", log)[1])
        raw[q] = item
        rows.append([q, f"{(item.get('ppl_ratio', 1) - 1) * 100:+.2f}%" if q != "f16" else "reference",
                     f"{item['same_top_token_pct']:.1f}%" if q != "f16" else "reference",
                     f"{item['arc_easy_accuracy'] * 100:.1f}%", f"-{lost} / +{gained}", f"{item['p_value']:.2f}"])
    return table(["Precision", "Perplexity change", "Same top token as F16", f"ARC-Easy accuracy (n={arc['f16']['n']})",
                  "Answers lost / gained vs F16", "Exact McNemar p"], rows), raw


def kernel(rows):
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["build"], r["quant"]), r["kind"]].append(r["tok_s"])
    keys = list(dict.fromkeys(k for k, _ in by))
    return (table(["Build", "Precision", "Prompt tok/s", "Generate tok/s"],
                  [[*k, spread(by[k, "prompt"]), spread(by[k, "generate"])] for k in keys]),
            {"/".join(k): {kind: statistics.median(by[k, kind]) for kind in ("prompt", "generate")} for k in keys})


def main(folder):
    rows = load(os.path.join(folder, "load.jsonl"))
    summary, md = {}, []
    for c in sorted({r["concurrency"] for r in rows}):
        t, summary[f"load_c{c}"] = load_table(rows, c, "stock")
        md += [f"## {c} concurrent user{'s' if c > 1 else ''}\n", t]
    t, summary["speculative_c1"] = load_table(load(os.path.join(folder, "spec.jsonl")), 1, "no-batching")
    md += ["## Speculative decoding, 1 user\n", t]
    t, summary["quality"] = quality(os.path.join(folder, "quality"))
    md += ["## Quality\n", t]
    t, summary["kernel"] = kernel(load(os.path.join(folder, "kernel.jsonl")))
    md += ["## Raw model speed by build and precision (llama-bench)\n", t]
    with open(os.path.join(folder, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(folder, "summary.md"), "w") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:])
