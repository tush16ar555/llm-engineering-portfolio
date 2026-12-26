#!/usr/bin/env bash
# Compare each precision with F16: KL divergence and perplexity on WikiText-2, then ARC-Easy accuracy.
set -euo pipefail
out=results/quality; mkdir -p "$out"
ppl=(build-native/bin/llama-perplexity -c 512 --chunks 40 -t 4 --device none)
"${ppl[@]}" -m models/1.5b-f16.gguf -f data/wikitext-2/test.csv --save-all-logits data/base.kld > "$out/ppl-f16.log" 2>&1
for q in q8_0 q4_0 q4_k_m; do
  "${ppl[@]}" -m "models/1.5b-$q.gguf" --kl-divergence-base data/base.kld --kl-divergence > "$out/kld-$q.log" 2>&1
done
for q in q8_0 q4_0 q4_k_m f16; do
  python3 scripts/quality.py build-native/bin/llama-server "models/1.5b-$q.gguf" data/ARC-Easy-Test.jsonl "$out/arc-$q.json" 500
done
