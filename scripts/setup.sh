#!/usr/bin/env bash
# Build the environments and download the weights. Needs uv, git-lfs, CUDA 12 in CUDA_HOME
# (default /usr/local/cuda) and HF_TOKEN with access to facebook/sam3.
#
#   bash scripts/setup.sh            # everything robolab/eval.sh needs
#   bash scripts/setup.sh train      # LLaMA-Factory, for orchestrator/train.sh
#   bash scripts/setup.sh <part> ... # one or more of: services openpi robolab weights train
#
# Installs under STACK (default envs/) and downloads PAT's weights to checkpoints/.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STACK="$(realpath -m "${STACK:-$ROOT/envs}")"
VOLOAGENT="$ROOT/third_party/VoLoAgent"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" HF_HUB_CACHE="${HF_HUB_CACHE:-$STACK/hf_cache}" UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
mkdir -p "$STACK" && cd "$STACK"

checkout() {   # checkout <dir> <url> <commit>
  [ -d "$1/.git" ] || git clone "$2" "$1"
  git -C "$1" checkout -q "$3"
}
python_env() { [ -x "$1/bin/python" ] || uv venv --python "$2" "$1"; }

services() {   # vLLM, the orchestrator, GraspGen, SAM3 and cuRobo
  python_env vllm 3.11
  uv pip install --python vllm/bin/python vllm==0.24.0 transformers==5.12.1 huggingface-hub==1.17.0 "prometheus-fastapi-instrumentator>=8.0.1"
  python_env orchestrator 3.11
  uv pip install --python orchestrator/bin/python -e "$VOLOAGENT"
  python_env tools 3.11
  uv pip install --python tools/bin/python torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
  uv pip install --python tools/bin/python -e "$VOLOAGENT" "sam3 @ git+https://github.com/Max-Fu/sam3@6fe87d64a5beb9084923d7a9e002741178635b09" \
    fastapi uvicorn timm==1.0.30 iopath==0.1.10 decord==0.6.0 pycocotools==2.0.11 hydra-core==1.3.7 omegaconf==2.3.1 einops psutil "setuptools<81" \
    "nvidia-curobo[cu13] @ git+https://github.com/NVlabs/curobo@v0.8.0" warp-lang==1.10.1
  checkout GraspGen https://github.com/NVlabs/GraspGen.git 2dd8852e1be60f5f9d277fafcc621835cdf59110
  python_env GraspGen/.venv 3.10
  uv pip install --python GraspGen/.venv/bin/python --find-links https://data.pyg.org/whl/torch-2.1.0+cu121.html \
    -e GraspGen -e "$VOLOAGENT" fastapi uvicorn transformers==4.48.3 tensordict==0.14.2 setuptools wheel
  CC=g++ CXX=g++ CUDAHOSTCXX=g++ TORCH_CUDA_ARCH_LIST="8.6;8.9;9.0" \
    uv pip install --python GraspGen/.venv/bin/python --no-build-isolation ./GraspGen/pointnet2_ops
}

openpi() {
  checkout openpi https://github.com/xuningy/openpi.git aa6420561529593114160d05e5ad155792b272f3
  (cd openpi && GIT_LFS_SKIP_SMUDGE=1 uv sync --python 3.11)
}

robolab() {   # Isaac Sim, RoboLab and RoboVoLo's tasks and objects
  git lfs install --skip-repo
  checkout RoboLab https://github.com/LukeLIN-web/RoboLab.git 4b5427ee81e4caf91df6ceeffb98d8349c99869a
  (cd RoboLab && git lfs pull && uv sync --python 3.11 --extra isaac50)
  uv pip install --python RoboLab/.venv/bin/python -e openpi/packages/openpi-client
  checkout RoboVoLo https://github.com/LukeLIN-web/RoboVoLo.git 9f0051005be57de0ab228aad670266b09b1eb093
  python_env RoboVoLo/.venv 3.11
  uv pip install --python RoboVoLo/.venv/bin/python -r RoboVoLo/requirements.txt
  local get=(RoboVoLo/.venv/bin/python RoboVoLo/download_simready_assets.py --agree-external-terms)
  # one of the 34 objects is not in the index, so both passes exit 1; the second writes the wrappers of the other 33
  "${get[@]}" RoboLab || true
  { "${get[@]}" --skip-download RoboLab || true; } | tee /dev/stderr | grep "COMPLETE: 3[34]/34" >/dev/null
  RoboVoLo/.venv/bin/python RoboVoLo/install.py RoboLab
}

weights() {
  local hf=(uvx --from huggingface-hub==1.17.0 hf download) f
  "${hf[@]}" juyil/PAT-orchestrator --local-dir "$ROOT/checkpoints/orchestrator"
  "${hf[@]}" juyil/PAT-pi05 --include "${PI05:-robolab}/*" --local-dir "$ROOT/checkpoints"
  "${hf[@]}" adithyamurali/GraspGenModels --include "checkpoints/graspgen_franka_panda*" --local-dir GraspGenModels
  "${hf[@]}" facebook/sam3 >/dev/null
  # Molmo2's remote code is loaded from beside the files the cache links to: link them to one another instead
  "${hf[@]}" allenai/Molmo2-8B >/dev/null
  find "$HF_HUB_CACHE/models--allenai--Molmo2-8B/snapshots" -type l | while read -r f; do ln -f "$(readlink -f "$f")" "$f"; done
}

train() {
  checkout LlamaFactory https://github.com/hiyouga/LLaMA-Factory.git 9ce6b663e9d87cd3c0cb42a1d3ff5cdfe292426d
  python_env LlamaFactory/.venv 3.12
  local install=(uv pip install --python LlamaFactory/.venv/bin/python)
  "${install[@]}" torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu129
  "${install[@]}" setuptools wheel packaging "hatchling>=1.18.0" editables
  "${install[@]}" --no-build-isolation -e LlamaFactory flash-attn -r LlamaFactory/requirements/liger-kernel.txt -r LlamaFactory/requirements/deepspeed.txt
  "${install[@]}" transformers==5.7.0
  "${install[@]}" tilelang==0.1.11 apache-tvm-ffi==0.1.11
  "${install[@]}" --no-deps triton==3.8.0 fla-core==0.5.2 flash-linear-attention==0.5.2
}

[ $# -gt 0 ] || set -- services openpi robolab weights
for part in "$@"; do
  case "$part" in services | openpi | robolab | weights | train) "$part" ;; *) echo "unknown part: $part" >&2; exit 1 ;; esac
done
