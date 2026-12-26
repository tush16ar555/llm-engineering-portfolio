"""Turn results/test/*.jsonl into results/summary.json, results/tables.md and results/accuracy.png."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import stats
from .run import ROOT, TASKS

NAMES = {
    "zero_shot": "Zero-shot", "rules": "Written rules", "few_shot_fixed": "Fixed examples",
    "few_shot_retrieved": "Retrieved examples", "reason_first": "Reason first",
    "extract_then_compute": "Extract, then compute in code",
}
MODELS = ["llama-3.2-3b", "ministral-3-3b", "gemma-3-4b"]


def load(folder: Path) -> dict:
    """{(task, model, strategy): rows sorted by item id}"""
    table: dict = {}
    for path in sorted(folder.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            table.setdefault((row["task"], row["model"], row["strategy"]), {})[row["id"]] = row
    return {key: [rows[i] for i in sorted(rows)] for key, rows in table.items()}


def summarise(table: dict) -> list[dict]:
    out, tests = [], []
    for (task, model, strategy), rows in sorted(table.items()):
        correct = [r["correct"] for r in rows]
        low, high = stats.bootstrap_ci(correct)
        entry = {
            "task": task, "model": model, "strategy": strategy, "n": len(rows),
            "correct": sum(correct), "accuracy": sum(correct) / len(rows), "ci_low": low, "ci_high": high,
            "invalid": sum(not r["valid"] for r in rows),
            "truncated": sum(r["stop"] == "length" for r in rows),
            "mean_prompt_tokens": float(np.mean([r["prompt_tokens"] for r in rows])),
            "mean_output_tokens": float(np.mean([r["completion_tokens"] for r in rows])),
        }
        if task == "billing":
            entry["verdict_accuracy"] = float(np.mean([r["verdict_correct"] for r in rows]))
        base = table.get((task, model, "zero_shot"))
        if strategy != "zero_shot" and base:
            assert [r["id"] for r in base] == [r["id"] for r in rows], "strategies must cover the same items"
            entry["fixed"], entry["broken"], entry["p"] = stats.mcnemar([r["correct"] for r in base], correct)
            tests.append(entry)
        out.append(entry)
    # One correction across every comparison in the study.
    if tests:
        for entry, adjusted in zip(tests, stats.holm([e["p"] for e in tests])):
            entry["p_holm"] = adjusted
    return out


def tables(summary: list[dict]) -> str:
    lines = []
    for task, cls in TASKS.items():
        rows = {(e["model"], e["strategy"]): e for e in summary if e["task"] == task}
        models = [m for m in MODELS if any(k[0] == m for k in rows)]
        models += sorted({k[0] for k in rows} - set(models))
        lines += [f"### {task}: accuracy [95% interval]", "",
                  "| Strategy | " + " | ".join(models) + " |", "|---" * (len(models) + 1) + "|"]
        for strategy in cls.strategies:
            cells = []
            for model in models:
                e = rows.get((model, strategy))
                if not e:
                    cells.append("not run")
                    continue
                mark = "*" if e.get("p_holm", 1) < 0.05 else ""
                cells.append(f"{e['accuracy']:.1%}{mark} [{e['ci_low']:.0%}, {e['ci_high']:.0%}]")
            lines.append(f"| {NAMES[strategy]} | " + " | ".join(cells) + " |")
        lines += ["", f"### {task}: cost per call and unusable replies", "",
                  "| Strategy | Model | Prompt tokens | Output tokens | Unusable | Cut off | Fixed / broken vs zero-shot | Adjusted p |",
                  "|---|---|---|---|---|---|---|---|"]
        for strategy in cls.strategies:
            for model in models:
                e = rows.get((model, strategy))
                if e:
                    change = f"{e['fixed']} / {e['broken']}" if "fixed" in e else "-"
                    p = f"{e['p_holm']:.2g}" if "p_holm" in e else "-"
                    lines.append(f"| {NAMES[strategy]} | {model} | {e['mean_prompt_tokens']:.0f} | "
                                 f"{e['mean_output_tokens']:.0f} | {e['invalid']}/{e['n']} | {e['truncated']}/{e['n']} | {change} | {p} |")
        lines.append("")
    return "\n".join(lines)


def chart(summary: list[dict], path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ramp = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#6aabf1", "#257de0", "#0f4a96"])
    titles = {"banking": "Banking intent routing (77 intents, 154 real messages)",
              "billing": "Invoice audit (60 synthetic invoices)"}
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 7.6), facecolor="#fcfcfb")
    for ax, (task, cls) in zip(axes, TASKS.items()):
        rows = {(e["model"], e["strategy"]): e["accuracy"] for e in summary if e["task"] == task}
        grid = np.array([[rows.get((m, s), np.nan) for m in MODELS] for s in cls.strategies])
        ax.pcolormesh(grid, cmap=ramp, vmin=0, vmax=1, edgecolors="#fcfcfb", linewidth=2)
        for y, x in np.ndindex(grid.shape):
            if not np.isnan(grid[y, x]):
                ax.text(x + .5, y + .5, f"{grid[y, x]:.0%}", ha="center", va="center", fontsize=12,
                        color="white" if grid[y, x] > .5 else "#0b0b0b")
        ax.set_xticks(np.arange(len(MODELS)) + .5, MODELS)
        ax.set_yticks(np.arange(len(cls.strategies)) + .5, [NAMES[s] for s in cls.strategies])
        ax.invert_yaxis()
        ax.xaxis.tick_top()
        ax.tick_params(length=0, labelsize=10.5, colors="#52514e")
        ax.set_title(titles[task], loc="left", fontsize=12.5, color="#0b0b0b", pad=12, fontweight="bold")
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(0.01, 0.01, "Accuracy on held-out items. Darker is better. 4-bit open models on CPU.",
             fontsize=9.5, color="#52514e")
    fig.tight_layout(rect=(0, .03, 1, 1), h_pad=2.5)
    fig.savefig(path, dpi=150)


def main():
    summary = summarise(load(ROOT / "results" / "test"))
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=2))
    (ROOT / "results" / "tables.md").write_text(tables(summary))
    chart(summary, ROOT / "results" / "accuracy.png")
    print(tables(summary))


if __name__ == "__main__":
    main()
