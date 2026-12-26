#!/usr/bin/env bash
# Serve one GGUF file on port 8101: scripts/serve.sh ~/models/llama-3.2-3b.gguf
# Set LLAMA_SERVER if llama-server is not on PATH.
# --swa-full lets Gemma reuse a cached prompt prefix, which its sliding-window
# attention otherwise prevents. It changes speed only.
exec "${LLAMA_SERVER:-llama-server}" -m "$1" --port 8101 -np 4 -c 20480 -t "${THREADS:-4}" --swa-full
