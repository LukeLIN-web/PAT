#!/usr/bin/env bash
# Install LADDER, its simulators and its Bridge policy.
#
#   bash scripts/setup_ladder.sh             # all three suites
#   bash scripts/setup_ladder.sh robolab     # RoboLab-Long
#   bash scripts/setup_ladder.sh widowx      # SimplerEnv-Long and RobotArena-Long
#
# PAT also needs scripts/setup.sh. Needs uv, curl, gcc, netcat and psmisc. LADDER's Bazel caches go to ~/.cache.
set -euo pipefail
STACK="$(realpath -m "${STACK:-$(dirname "${BASH_SOURCE[0]}")/../envs}")"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$STACK/hf_cache}"
mkdir -p "$STACK" && cd "$STACK"
[ -d ladder ] || git clone https://github.com/insait-institute/ladder.git
git -C ladder checkout -q 8703b9d02bfe5e20b7d544bd5ecd71234586246a
# let ladder/eval_robolab_long.sh choose Isaac Sim's render GPU
LAUNCHER=ladder/ladder/components/inference/robots/robolab/scripts/vlam_robolab.sh
# shellcheck disable=SC2016
grep -q KIT_EXTRA_ARGS "$LAUNCHER" || sed -i 's|\(kit_${ROBOT_PORT}_$$.log\)"|\1 ${KIT_EXTRA_ARGS:-}"|' "$LAUNCHER"
grep -q KIT_EXTRA_ARGS "$LAUNCHER"

# python3 for LADDER's scripts, and the packages ladder/plugin_robolab.py adds to LADDER's Python 3.10
uv venv --allow-existing --python 3.10 ladder_env
GIT_LFS_SKIP_SMUDGE=1 uv pip install --python ladder_env/bin/python pyyaml websockets==16.1.1 \
  "openpi-client @ git+https://github.com/xuningy/openpi@aa6420561529593114160d05e5ad155792b272f3#subdirectory=packages/openpi-client"
export PATH="$STACK/ladder_env/bin:$PATH"

[ $# -gt 0 ] || set -- robolab widowx
I=//ladder/components/inference TARGETS=()
for part in "$@"; do
  case "$part" in
    robolab) TARGETS+=("$I/robots/robolab:env_server" "$I/robots/robolab:export_robolab_results" "$I/models/plugin:run_model" "$I/models/external/openpi:run_model") ;;
    widowx) TARGETS+=("$I/robots/simpler:simpler_server" "$I/robots/robot_arena:robot_arena_server" "$I/models/vlams:run_model" "$I/models/vlams:batch_inference_server") ;;
    *) echo "unknown part: $part" >&2; exit 1 ;;
  esac
done
cd ladder
# shellcheck source=/dev/null
source scripts/lib/common.sh   # puts bazel on PATH
bazel build --experimental_scale_timeouts=6 "${TARGETS[@]}"
case " $* " in *" widowx "*) bazel run //ladder/components/dashboard:fetch -- policy --repo INSAIT-Institute/LADDER-Bridge-Policy ;; esac
