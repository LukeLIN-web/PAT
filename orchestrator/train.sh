#!/usr/bin/env bash
# Fine-tune Qwen3.8-27B on orchestrator/make_sft.py's data, then merge and quantize it for orchestrator/serve.sh.
#
#   GPUS=0,1,2,3,4,5,6,7 bash orchestrator/train.sh data/orchestrator checkpoints/my_orchestrator [LLaMA-Factory key=value ...]
#
# The number of GPUs must divide 32. The weights to serve are <out>/fp8.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="$(realpath "${1:?usage: GPUS=0,1,... orchestrator/train.sh <data dir> <out dir> [key=value ...]}")"
OUT="$(realpath -m "${2:?name the output directory}")"; shift 2
LF="${STACK:-$ROOT/envs}/LlamaFactory"
IFS=, read -r -a CARDS <<<"${GPUS:?GPUS=0,1,... is required}"
[ $((32 % ${#CARDS[@]})) = 0 ] || { echo "the number of GPUs must divide 32" >&2; exit 1; }
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" CUDA_VISIBLE_DEVICES="$GPUS" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 DISABLE_VERSION_CHECK=1
export PATH="$LF/.venv/bin:$CUDA_HOME/bin:$PATH"
cd "$LF"
FORCE_TORCHRUN=1 llamafactory-cli train "$ROOT/configs/orchestrator.yaml" dataset_dir="$DATA" output_dir="$OUT/lora" \
  gradient_accumulation_steps=$((32 / ${#CARDS[@]})) deepspeed=examples/deepspeed/ds_z3_config.json "$@"
python "$ROOT/orchestrator/merge_lora.py" "$OUT/lora" "$OUT/merged"
python "$ROOT/orchestrator/quantize_fp8.py" "$OUT/merged" "$OUT/fp8"
rm -r "$OUT/merged"
echo "serve $OUT/fp8"
