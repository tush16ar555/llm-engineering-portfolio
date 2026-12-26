#!/usr/bin/env bash
# Reproduces every number in results/. MODEL may be a Hub id or a local folder.
set -euo pipefail
MODEL=${MODEL:-google/flan-t5-base}
py=${PYTHON:-python}
ev() { $py -m intent_lora.evaluate --model "$MODEL" "$@"; }
$py -m intent_lora.baseline
$py -m intent_lora.train --model "$MODEL" --out adapters/lora
ev --name lora --adapter adapters/lora
ev --name lora_free --adapter adapters/lora --free
ev --name lora_on_4bit --adapter adapters/lora --four-bit
ev --name base_short --prompt short
ev --name base_list --prompt list
ev --name base_list_free --prompt list --free
$py -m intent_lora.train --model "$MODEL" --out adapters/qlora --four-bit
ev --name qlora --adapter adapters/qlora --four-bit
