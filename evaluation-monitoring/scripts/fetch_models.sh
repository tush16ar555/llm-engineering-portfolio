#!/usr/bin/env bash
# Downloads the four models (about 2.8 GB) from Docker Hub's ai/ namespace and checks each SHA-256.
set -euo pipefail
dir="${MODEL_DIR:-$(dirname "$0")/../models}"; mkdir -p "$dir"
get() {
  local repo=$1 digest=$2 out="$dir/$3" token
  [ -f "$out" ] && echo "$digest  $out" | sha256sum -c --quiet && return
  token=$(curl -fsS "https://auth.docker.io/token?service=registry.docker.io&scope=repository:$repo:pull" | python3 -c "import json,sys; print(json.load(sys.stdin)['token'])")
  curl -fSL --retry 3 -H "Authorization: Bearer $token" "https://registry-1.docker.io/v2/$repo/blobs/sha256:$digest" -o "$out"
  echo "$digest  $out" | sha256sum -c
}
get ai/smollm2 61b6f90dd515fd3bffbd0f6ba716e87555dde77d9b0573a562c2c5e62afc4909 smollm2-1.7b-q4.gguf
get ai/smollm2 fcb111da119fa42ab856d491088a844b290579e9810bd0792252297d8c6cd7a8 smollm2-360m-q8.gguf
get ai/qwen3 b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897 qwen3-1.7b-q4.gguf
get ai/nomic-embed-text-v1.5 f7af6f66802f4df86eda10fe9bbcfc75c39562bed48ef6ace719a251cf1c2fdb nomic-embed.gguf
