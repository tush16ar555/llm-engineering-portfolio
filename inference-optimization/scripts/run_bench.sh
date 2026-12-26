#!/usr/bin/env bash
# Speed and memory benchmark, about 14 minutes per repeat. Keep the machine otherwise idle.
# Repeats interleave all setups so that slow drift of the machine affects each of them.
set -euo pipefail
out=${OUT:-results}; mkdir -p "$out"
for r in $(seq 0 $((${REPEATS:-4} - 1))); do
  python3 scripts/loadtest.py configs.json --only stock,final,no-native,no-quant,no-prefix-cache,no-batching,final-q4_0 \
    --levels 1:4,8:24 --first-repeat "$r" --repeats 1 --out "$out/load.jsonl"
  python3 scripts/loadtest.py configs.json --only no-batching,spec-draft,spec-ngram \
    --levels 1:6 --first-repeat "$r" --repeats 1 --out "$out/spec.jsonl"
  for bq in portable:f16 portable:q8_0 avx2:f16 avx2:q8_0 avx2:q4_0 native:f16 native:q8_0 native:q4_0 native:q4_k_m; do
    b=${bq%:*} q=${bq#*:}
    "build-$b/bin/llama-bench" -m "models/1.5b-$q.gguf" -p 128 -n 24 -r 1 -t 4 -o jsonl 2>/dev/null |
      python3 -c '
import json, sys
build, quant, repeat = sys.argv[1:]
for line in sys.stdin:
    d = json.loads(line)
    kind = "prompt" if d["n_prompt"] else "generate"
    print(json.dumps({"build": build, "quant": quant, "repeat": int(repeat), "kind": kind, "tok_s": d["avg_ts"]}))
' "$b" "$q" "$r" >> "$out/kernel.jsonl"
  done
done
