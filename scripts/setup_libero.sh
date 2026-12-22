#!/usr/bin/env bash
# Install LIBERO-Plus, LIBERO-MAX, the LIBERO-PRO tasks LIBERO-MAX builds on, and their simulator environment.
# Needs uv, unzip and ImageMagick 6 (apt install libmagickwand-dev). Run it after
#
#   PI05=libero bash scripts/setup.sh services openpi weights
#   bash scripts/setup_libero.sh
#
# Installs LIBERO-MAX, LIBERO-plus, LIBERO-PRO, libero_pro_data, libero_config and libero under STACK (default envs/).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STACK="$(realpath -m "${STACK:-$ROOT/envs}")"
mkdir -p "$STACK" && cd "$STACK"

checkout() {   # checkout <dir> <url> <commit>
  [ -d "$1/.git" ] || git clone "$2" "$1"
  git -C "$1" checkout -q "$3"
}
checkout LIBERO-MAX https://github.com/liberomax/LIBERO-MAX.git 01625e290b1aa07511bdc820781e635e851353cc
checkout LIBERO-plus https://github.com/sylvestf/LIBERO-plus.git 4976dc30028e805ff8094b55501d532c48fec182
checkout LIBERO-PRO https://github.com/Zxy-MLlab/LIBERO-PRO.git 2b910b5b5f53016bef9907632f6f840f1ce2229c

PY="$STACK/libero/bin/python"
[ -x "$PY" ] || uv venv --python 3.10 libero
uv pip install --python "$PY" torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python "$PY" mujoco==3.2.6 robosuite==1.4.0 numpy==1.26.4 numba==0.68.0 scipy==1.15.3 bddl==1.0.1 gym==0.25.2 \
  easydict==1.9 cloudpickle==3.1.2 future==1.0.0 termcolor==3.3.0 pyyaml==6.0.3 h5py==3.16.0 tqdm matplotlib==3.10.9 imageio==2.38.0 \
  pillow==12.3.0 opencv-python-headless==4.11.0.86 scikit-image==0.25.2 wand==0.7.2 websockets==16.1.1 huggingface-hub==2.3.0 \
  -e openpi/packages/openpi-client
# robosuite logs to one file in /tmp, which two users cannot share
sed -i 's/^FILE_LOGGING_LEVEL = .*/FILE_LOGGING_LEVEL = None/' "$("$PY" -c 'import importlib.util; print(importlib.util.find_spec("robosuite").submodule_search_locations[0])')/macros.py"

plus="$STACK/LIBERO-plus/libero/libero"
if [ ! -d "$plus/assets" ]; then
  unpacked="$(mktemp -d "$STACK/assets.XXXX")"
  libero/bin/hf download Sylvest/LIBERO-plus assets.zip --repo-type dataset --local-dir "$unpacked"
  unzip -q "$unpacked/assets.zip" -d "$unpacked"
  mv "$(find "$unpacked" -type d -path '*LIBERO-plus-0/assets' -prune)" "$plus/assets"
  rm -r "$unpacked"
fi
mkdir -p libero_config/plus
printf '{"benchmark_root": "%s", "bddl_files": "%s", "init_states": "%s", "assets": "%s", "datasets": "%s"}\n' \
  "$plus" "$plus/bddl_files" "$plus/init_files" "$plus/assets" "$plus/datasets" > libero_config/plus/config.yaml
PATH="$STACK/libero/bin:$PATH" "$PY" LIBERO-MAX/scripts/setup_libero_pro_substrate.py --libero-pro-root LIBERO-PRO \
  --dataset-root libero_pro_data --config-dir libero_config/pro
