# shellcheck shell=bash
# The MolmoSpaces simulator, sourced by eval.sh and collect.sh after scripts/stack.sh.
MS="$STACK/molmospaces"; PY="$MS/.venv/bin/python"
[ -x "$PY" ] || die "no $PY, run scripts/setup_molmospaces.sh"
MLSPACES_ASSETS_DIR="$(realpath "$STACK/molmospaces_data/assets")" || exit 1
MLSPACES_CACHE_DIR="$(realpath "$STACK/molmospaces_data/cache")" || exit 1

simulate() {   # simulate <name> <gpu> [VAR=value ...] -- <python argument ...>: run it in the MolmoSpaces environment, rendering on <gpu>
  local name="$1" gpu="$2" egl; shift 2
  local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  egl="$(env -u CUDA_VISIBLE_DEVICES MUJOCO_GL=egl "$PY" "$ROOT/molmospaces/egl_index.py" "$gpu")" || exit 1
  serve "$name" "$gpu" "$MS" MLSPACES_ASSETS_DIR="$MLSPACES_ASSETS_DIR" MLSPACES_CACHE_DIR="$MLSPACES_CACHE_DIR" PYTHONPATH="$ROOT/molmospaces" \
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID="$egl" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    NUMEXPR_NUM_THREADS=2 "${envs[@]}" -- "$PY" "$@"
  wait "${PIDS[$name]}" || die "$name failed, see $OUT/services/$name.log"
}
