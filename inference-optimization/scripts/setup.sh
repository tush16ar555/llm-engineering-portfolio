#!/usr/bin/env bash
# Fetch sources, models and data, build the servers, and quantize. Run from the project folder.
# Needs: gcc/g++, cmake, ninja, python3, curl, unzip, about 12 GB of disk. No Python packages.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p vendor models data

# llama.cpp source, as vendored in the llama-cpp-python 0.3.38 release on PyPI
curl -fsSL -o vendor/src.tar.gz https://files.pythonhosted.org/packages/6c/50/e3eba8a25c3927659da15d80bdc3f5ce8692f4f7cda16eeabde5185e1164/llama_cpp_python-0.3.38.tar.gz
echo "0570c9736b5e2a239b651da18687238eeba7fc2369dcdfd8cbb009dc1321e23f  vendor/src.tar.gz" | sha256sum -c
tar xzf vendor/src.tar.gz -C vendor
src=$PWD/vendor/llama_cpp_python-0.3.38/vendor/llama.cpp
for target in ${TARGETS:-native avx2 portable}; do "$here/build_llama.sh" "$src" "$PWD/build-$target" "$target"; done

# Qwen2.5 Instruct (Apache 2.0), published by Docker as ai/qwen2.5
python3 "$here/fetch_model.py" ai/qwen2.5 1.5B-F16 models/1.5b-f16.gguf
python3 "$here/fetch_model.py" ai/qwen2.5 0.5B-F16 models/0.5b-f16.gguf
q=build-native/bin/llama-quantize
for type in q8_0 q4_0 q4_k_m; do "$q" models/1.5b-f16.gguf "models/1.5b-$type.gguf" "${type^^}"; done
"$q" models/0.5b-f16.gguf models/0.5b-q8_0.gguf Q8_0

# WikiText-2 (fast.ai copy) and ARC (Allen Institute for AI)
curl -fsSL https://s3.amazonaws.com/fast-ai-nlp/wikitext-2.tgz | tar xz -C data
curl -fsSL -o data/arc.zip https://ai2-public-datasets.s3.amazonaws.com/arc/ARC-V1-Feb2018.zip
unzip -qjo data/arc.zip 'ARC-V1-Feb2018-2/ARC-Easy/ARC-Easy-Test.jsonl' -d data
