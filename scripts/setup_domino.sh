#!/usr/bin/env bash
# Install DOMINO, its simulator environment, assets and pi0.5 environment, and download DOMINO's pi0.5 checkpoint.
# Needs uv, git-lfs, unzip and a CUDA toolkit from 12.6 to 12.9 in CUDA_HOME (default /usr/local/cuda).
#
#   bash scripts/setup_domino.sh        # everything domino/eval.sh needs besides vLLM and PAT's weights (scripts/setup.sh)
#   bash scripts/setup_domino.sh data   # DOMINO's training data for the bootstrapping round, into data/domino
#
# Installs STACK/DOMINO (STACK defaults to envs/) and checkpoints/domino_base.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STACK="$(realpath -m "${STACK:-$ROOT/envs}")"
D="$STACK/DOMINO" DATA="$ROOT/data/domino" BASE="$ROOT/checkpoints/domino_base"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
mkdir -p "$STACK"

checkout() {   # checkout <dir> <url> <commit>
  [ -d "$1/.git" ] || git clone "$2" "$1"
  git -C "$1" checkout -q "$3"
}
hf_dataset() {   # hf_dataset <repo> <commit> <dir> <pattern ...>
  uvx --from huggingface-hub==1.17.0 hf download "$1" --repo-type dataset --revision "$2" --local-dir "$3" "${@:4}"
}

if [ "${1:-}" = data ]; then
  hf_dataset H-EmbodVis/DOMINO 8da54aa2e08b5b4d691ba79822c92f669144de83 "$DATA" --include "dataset/*/aloha-agilex_clean_level1_50.zip"
  for zip in "$DATA"/dataset/*/*.zip; do unzip -q -o "$zip" -d "$(dirname "$zip")" && rm "$zip"; done
  exit
fi

checkout "$D" https://github.com/H-EmbodVis/DOMINO.git 9c94f2d3a700fff3b65f041df4038d497139ed1f
PY="$D/.venv/bin/python"
[ -x "$PY" ] || uv venv --managed-python --python 3.10 "$D/.venv"
uv pip install --python "$PY" -r "$D/script/requirements.txt" "setuptools<80" toppra ninja wheel websockets msgpack-numpy opencv-python-headless
# the two edits of DOMINO's script/_install.sh
sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' "$("$PY" -c 'import sapien; print(sapien.__path__[0])')/wrapper/urdf_loader.py"
sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' \
  "$("$PY" -c 'import mplib; print(mplib.__path__[0])')/planner.py"
checkout "$D/envs/curobo" https://github.com/NVlabs/curobo.git d64c4b005459db10c5dd867d8b30a87d5bda9bdb   # v0.7.8
PATH="$CUDA_HOME/bin:$PATH" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6;8.9;9.0}" \
  uv pip install --python "$PY" --no-build-isolation -e "$D/envs/curobo" warp-lang==1.11.1

if [ ! -d "$D/assets/objects" ]; then
  hf_dataset TianxingChen/RoboTwin2.0 3dc3b798668feb99ac61cc9086d84cbcc3d79186 "$D/assets" background_texture.zip embodiments.zip objects.zip
  for name in background_texture embodiments objects; do unzip -q -o "$D/assets/$name.zip" -d "$D/assets" && rm "$D/assets/$name.zip"; done
fi
(cd "$D" && "$PY" script/update_embodiment_config_path.py)

(cd "$D/policy/pi05" && GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen)
uv pip install --python "$D/policy/pi05/.venv/bin/python" orbax-checkpoint==0.11.13   # its training code needs newer than the lock
uv run --no-project --with gdown==7.0.1 python -I - "$BASE" <<'PY'
import pathlib
import sys

import gdown

step = "20260216-pi05-domino_dynamic_task-dynamic-35task/30000/"
for file in gdown.download_folder(id="1QFuQjSKOM1R7KyZ4l7jb6PmWzz0q1xf0", skip_download=True, quiet=True):
    name = file.path.removeprefix(step)
    if name.startswith(("params/", "assets/")):
        out = pathlib.Path(sys.argv[1], name)
        out.parent.mkdir(parents=True, exist_ok=True)
        gdown.download(id=file.id, output=str(out), resume=True)
PY
