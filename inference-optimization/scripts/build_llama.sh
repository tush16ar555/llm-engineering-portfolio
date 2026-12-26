#!/usr/bin/env bash
# Build llama.cpp for one CPU target. usage: build_llama.sh <llama.cpp source dir> <build dir> <portable|avx2|native>
#   portable : baseline x86-64 only, the same feature set the conda-forge CPU package reports
#   avx2     : AVX2/FMA/F16C, a typical "runs on any recent server" binary
#   native   : everything the build machine supports (AVX-512, VNNI, AMX when present)
set -euo pipefail
src=$1 out=$2 target=$3
off=(-DGGML_NATIVE=OFF -DGGML_SSE42=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_BMI2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF)
on=(-DGGML_NATIVE=OFF -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_BMI2=ON -DGGML_FMA=ON -DGGML_F16C=ON)
case $target in
  portable) flags=("${off[@]}") ;;
  avx2) flags=("${on[@]}") ;;
  native) flags=(-DGGML_NATIVE=ON) ;;
  *) echo "unknown target $target" >&2; exit 2 ;;
esac
cmake -S "$src" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF "${flags[@]}"
cmake --build "$out" --target llama-server llama-bench llama-perplexity llama-quantize
