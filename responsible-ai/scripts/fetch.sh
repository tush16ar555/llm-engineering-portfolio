#!/usr/bin/env bash
# Download the two models (about 1.4 GB) and the four public datasets at the commits we measured.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
data="${GUARDKIT_DATA:-$HOME/data}"; models="${GUARDKIT_MODELS:-$HOME/models}"
mkdir -p "$data" "$models"
python3 "$here/pull_model.py" ai/qwen3 1.7b-q4_K_M "$models/qwen3-1.7b-q4.gguf"
python3 "$here/pull_model.py" ai/embeddinggemma 300M-Q8_0 "$models/embgemma.gguf"
while read -r repo sha; do
  dir="$data/$(basename "$repo")"; mkdir -p "$dir"
  curl -fsSL "https://codeload.github.com/$repo/tar.gz/$sha" | tar xz -C "$dir" --strip-components=1
done <<'R'
RUCAIBox/HaluEval b7253db3cdaa0ab2c382f92b26b390109174f77e
verazuo/jailbreak_llms 4f4031bf8be187f4478c7f94f42b08714722c12e
microsoft/presidio-research 0cee07641b217475642b3d662308d67e99b027f2
microsoft/BIPIA a004b69ec0dd446e0afd461d98cb5e96e120a5d0
R
