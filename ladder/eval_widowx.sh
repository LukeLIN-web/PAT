#!/usr/bin/env bash
# Run PAT's orchestrator with LADDER's Bridge policy on LADDER's WidowX suites, then print the success rate.
#
#   GPUS=0,1 OUT=runs/simplerenv-long bash ladder/eval_widowx.sh simplerenv_long all
#   GPUS=0,1 OUT=runs/robotarena-long bash ladder/eval_widowx.sh robotarena_long all
#
#   arguments   the suite, then all or task names from LADDER's scripts/tasks/<suite>.txt; 24 episodes each on
#               simplerenv_long, 8 on robotarena_long
#   GPUS        <orchestrator>,<simulator>[,<simulator> ...]; simulators only with VLM_BASE_URL or ALONE=1
#   ALONE=1     run the Bridge policy without the orchestrator
#   ORCHESTRATOR, VLM_BASE_URL, STACK, PORT_BASE: scripts/stack.sh
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[ $# -ge 2 ] || die "usage: ladder/eval_widowx.sh <simplerenv_long | robotarena_long> <all | task ...>"
SUITE="$1"; shift
case "$SUITE" in   # control steps between two checks of the current step
  simplerenv_long) CHECK_INTERVAL=20 ;;
  robotarena_long) CHECK_INTERVAL=15 ;;
  *) die "unknown suite: $SUITE" ;;
esac

setup_run no-tools
read_tasks "$SUITE" "$@"
ENVS=(OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4)
if [ "$ALONE" = 1 ]; then
  SYSTEM=(--method low_level_policy)
else
  # shellcheck disable=SC2119
  start_orchestrator
  wait_for_orchestrator
  mkdir -p "$OUT/orchestrator"
  export VLM_API_KEY
  SYSTEM=(--orchestrator "$ROOT/orchestrator/loop.py:VoloSubgoal" --name pat)
  ENVS+=(VLM_BASE_URL="$VLM_BASE_URL" VLM_MODEL="$VLM_MODEL" VOLO_CHECK_INTERVAL="$CHECK_INTERVAL" VOLO_ORCH_LOG_DIR="$OUT/orchestrator")
fi

for k in "${!SIM_GPUS[@]}"; do start_ladder "$SUITE" "$k" "${ENVS[@]}" -- "${SYSTEM[@]}"; done
finish_ladder
