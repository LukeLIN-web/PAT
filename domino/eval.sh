#!/usr/bin/env bash
# Run PAT on DOMINO's 35 dynamic tasks (100 fixed episodes each), then print the success rates.
#
#   GPUS=0,1 OUT=runs/domino bash domino/eval.sh [task ...]
#
#   GPUS        <orchestrator>,<simulator>[,<simulator> ...], 48 GB each; every simulator GPU also holds one pi0.5.
#               With ALONE=1 or VLM_BASE_URL, leave out <orchestrator>
#   PI05        pi0.5 checkpoint (default checkpoints/domino); checkpoints/domino_base is DOMINO's own
#   COLLECT=1   run 200 other starts of each task with the training instructions and save the successful episodes' frames
#   EPISODES=n  only the first n episodes of each task;  WORKERS=n  simulators per GPU (default 4)
#   ORCHESTRATOR, VLM_BASE_URL, ALONE, STACK, PORT_BASE: scripts/stack.sh
# The same command again runs the episodes that are missing in OUT.
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/stack.sh"
PI05="$(realpath "${PI05:-$ROOT/checkpoints/domino}")"
[ -d "$PI05/params" ] || die "no pi0.5 checkpoint in $PI05"
LIST=eval ARGS=()
[ "${COLLECT:-0}" = 1 ] && LIST=collect ARGS+=(--collect)
[ -z "${EPISODES:-}" ] || ARGS+=(--episodes "$EPISODES")
TASKS=("$@")
[ $# -ge 1 ] || for list in "$ROOT/domino/episodes/$LIST"/*.json; do TASKS+=("$(basename "$list" .json)"); done
for task in "${TASKS[@]}"; do [ -f "$ROOT/domino/episodes/$LIST/$task.json" ] || die "unknown task $task"; done

setup_run no-tools
CLIENT_ENV=(PYTHONPATH="$ROOT/orchestrator:$STACK/DOMINO/policy/pi05/packages/openpi-client/src"
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4)
if [ "$ALONE" != 1 ]; then
  mkdir -p "$OUT/orchestrator"
  ARGS+=(--orchestrator)
  CLIENT_ENV+=(VLM_BASE_URL="$VLM_BASE_URL" VLM_MODEL="$VLM_MODEL" VOLO_CHECK_INTERVAL=40 VOLO_ORCH_LOG_DIR="$OUT/orchestrator")
fi
# shellcheck disable=SC2119
start_orchestrator
for g in "${!SIM_GPUS[@]}"; do
  serve "pi05-$g" "${SIM_GPUS[$g]}" "$STACK/DOMINO/policy/pi05" XLA_PYTHON_CLIENT_MEM_FRACTION="${VLA_MEM:-0.3}" -- \
    .venv/bin/python "$ROOT/domino/serve_pi05.py" --checkpoint "$PI05" --port $((VLA_PORT + 30 + g))
done
for g in "${!SIM_GPUS[@]}"; do wait_for "pi05-$g" $((VLA_PORT + 30 + g)); done
wait_for_orchestrator

SHARDS=4
UNITS=(); for ((s = 0; s < SHARDS; s++)); do for task in "${TASKS[@]}"; do UNITS+=("$task $s"); done; done
CLAIMS="$(mktemp -d)"
mkdir -p "$OUT/logs"
worker() {   # worker <index>: take units until none is left
  local g=$(($1 % ${#SIM_GPUS[@]})) i task shard
  cd "$STACK/DOMINO" || return 1
  for i in "${!UNITS[@]}"; do
    mkdir "$CLAIMS/$i" 2>/dev/null || continue
    read -r task shard <<<"${UNITS[$i]}"
    VLM_API_KEY="${VLM_API_KEY:-}" env CUDA_VISIBLE_DEVICES="${SIM_GPUS[$g]}" "${CLIENT_ENV[@]}" .venv/bin/python "$ROOT/domino/client.py" --task "$task" \
      --list "$ROOT/domino/episodes/$LIST/$task.json" --server "ws://127.0.0.1:$((VLA_PORT + 30 + g))" --out "$OUT" \
      --shard "$shard/$SHARDS" "${ARGS[@]}" > "$OUT/logs/$task-$shard.log" 2>&1 < /dev/null ||
      { echo "$task stopped early, see $OUT/logs/$task-$shard.log" >&2; touch "$CLAIMS/failed"; }
  done
}
WORKER_PIDS=()
set -m   # each worker in its own process group, for stop_services
for ((w = 0; w < ${#SIM_GPUS[@]} * ${WORKERS:-4}; w++)); do worker "$w" & PIDS[worker$w]=$!; WORKER_PIDS+=($!); done
set +m
wait "${WORKER_PIDS[@]}"
python3 "$ROOT/domino/score.py" "$OUT" | tee "$OUT/summary.txt"
[ ! -e "$CLAIMS/failed" ] || die "episodes are missing; run the same command again"
rm -rf "$CLAIMS"
