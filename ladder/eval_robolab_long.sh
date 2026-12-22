#!/usr/bin/env bash
# Run PAT on LADDER's RoboLab-Long, then print the success rate.
#
#   GPUS=0,1,2,3 OUT=runs/robolab-long bash ladder/eval_robolab_long.sh all
#
#   arguments   all, or task names from LADDER's scripts/tasks/robolab_long.txt; 8 episodes each
#   PI05        pi0.5 checkpoint (default checkpoints/robolab); gs://openpi-assets-simeval/pi05_droid_jointpos is the frozen one
#   ALONE=1     run pi0.5 without the orchestrator; GPUS then lists simulators only
#   SLOTS=2     simulators per GPU (default 1)
#   GPUS, ORCHESTRATOR, VLM_BASE_URL, STACK, PORT_BASE: scripts/stack.sh
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[ $# -ge 1 ] || die "usage: ladder/eval_robolab_long.sh <all | task ...>"
PI05="${PI05:-$ROOT/checkpoints/robolab}"
SLOTS="${SLOTS:-1}"

if [ "$ALONE" = 1 ]; then   # LADDER runs pi0.5 inside its own process
  setup_run no-tools
  read_tasks robolab_long "$@"
  case "$PI05" in *://*) ;; *) PI05="$(realpath "$PI05")" || exit 1 ;; esac
  SYSTEM=(--method low_level_policy)
  ENVS=(EXTRA_RUN_ARGS="--policy_config.model_config.checkpoint_dir=$PI05")
else
  setup_run
  read_tasks robolab_long "$@"
  PROXIES=$(((8 * SLOTS + 2) * ${#SIM_GPUS[@]}))   # a simulator runs 8 episodes at once
  start_vla pi05_droid_jointpos "$PI05"
  start_tools curobo
  wait_for vla "$VLA_PORT"
  start_proxies "$PROXIES" GRASP_ROBOTIQ_DEPTH_CORRECTION_M=0.0277 -- --check-interval 80 --motion-planner curobo
  mkdir -p "$OUT/locks"
  SYSTEM=(--agent "$ROOT/ladder/plugin_robolab.py:PAT" --name pat)
  ENVS=(PAT_PROXY_PORTS="$PROXY_PORT-$((PROXY_PORT + PROXIES - 1))" PAT_LOCK_DIR="$OUT/locks" PAT_SITE="$(echo "$STACK"/ladder_env/lib/python*/site-packages)")
fi

for k in "${!SIM_GPUS[@]}"; do
  start_ladder robolab_long "$k" LANES_PER_GPU="$SLOTS" "${ENVS[@]}" \
    KIT_EXTRA_ARGS="--/renderer/multiGpu/enabled=false --/renderer/activeGpu=${SIM_GPUS[$k]}" -- "${SYSTEM[@]}"
  # the first simulator fills Isaac Sim's caches before the others start
  while [ "$k" = 0 ] && kill -0 "${PIDS[ladder0]}" 2>/dev/null && [ -z "$(find "$OUT/part0" -name run_model.log 2>/dev/null)" ]; do sleep 5; done
done
finish_ladder
