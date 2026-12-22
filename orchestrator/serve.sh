#!/usr/bin/env bash
# Serve the orchestrator: bash orchestrator/serve.sh <weights dir> [vllm serve argument ...]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_BIN="${VLLM_BIN:-${STACK:-$ROOT/envs}/vllm/bin}"
MODEL="$(realpath "${1:?usage: serve.sh <weights dir> [vllm serve argument ...]}")"; shift
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" PATH="$VLLM_BIN:$PATH"
exec vllm serve "$MODEL" --max-num-seqs 32 --max-model-len 32768 --no-enable-prefix-caching \
  --limit-mm-per-prompt '{"image": 8, "video": 0}' --default-chat-template-kwargs '{"enable_thinking": false}' "$@"
