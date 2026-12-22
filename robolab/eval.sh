#!/usr/bin/env bash
# Run PAT on RoboLab tasks, then print the success rates.
#
#   GPUS=0,1,2,3 OUT=runs/robovolo bash robolab/eval.sh 3 robovolo
#
#   arguments   episodes per task, then robovolo, robolab-120 or task names
#   PI05        pi0.5 checkpoint (default checkpoints/robolab); gs://openpi-assets-simeval/pi05_droid_jointpos is the frozen one
#   INSTRUCTION_TYPE=vague   RoboLab's vague instructions
#   SHIFT_CM, YAW=1, SEED    move (and turn) each episode's objects by up to SHIFT_CM
#   TASK_DIR                 take the tasks from robolab/make_tasks.py's output
#   MAX_EPISODE_S            cap on the time budget
#   RECORD_FRAMES=<dir>      save pi0.5's inputs and actions for training
#   GIVE_UP=n                stop a task after n episodes without a success
#   INJECT="drop displace"   one scripted failure per episode
#   VIDEO=1  SLOTS=2 (simulators per GPU)  GPUS, ORCHESTRATOR, VLM_BASE_URL, ALONE, STACK, PORT_BASE: scripts/stack.sh
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/stack.sh"
RUNS="${1:?usage: robolab/eval.sh <episodes per task> <robovolo | robolab-120 | task ...>}"; shift
[ $# -ge 1 ] || die "name the tasks"
PY="$STACK/RoboLab/.venv/bin/python"
case "$1" in
  robovolo) mapfile -t TASKS < <("$PY" -c 'import json, sys; [print(t["description"]) for t in json.load(open(sys.argv[1]))]' "$STACK/RoboVoLo/tasks.json") ;;
  robolab-120) mapfile -t TASKS < <("$PY" -c 'import json, sys; [print(t["task_name"]) for t in json.load(open(sys.argv[1]))]' "$STACK/RoboLab/robolab/tasks/_metadata/task_metadata.json") ;;
  *) TASKS=("$@") ;;
esac
[ ${#TASKS[@]} -ge 1 ] || die "no tasks"
PI05="${PI05:-$ROOT/checkpoints/robolab}"
SLOTS="${SLOTS:-2}"

setup_run
start_vla pi05_droid_jointpos "$PI05"
[ "$ALONE" = 1 ] || start_tools curobo
wait_for vla "$VLA_PORT"
WORKERS=$(( ${#SIM_GPUS[@]} * SLOTS )); [ "$WORKERS" -le ${#TASKS[@]} ] || WORKERS=${#TASKS[@]}
start_proxies "$WORKERS" -- --check-interval 80 --use-front-camera --motion-planner curobo --enable-gt-metrics --gt-metric-types all

ARGS=(--runs "$RUNS" --out "$OUT/episodes" --instruction-type "${INSTRUCTION_TYPE:-default}" --seed "${SEED:-0}"
  --shift "$(awk "BEGIN { print ${SHIFT_CM:-0} / 100 }")")
[ "${YAW:-0}" = 1 ] && ARGS+=(--yaw)
[ "${VIDEO:-0}" = 1 ] && ARGS+=(--video)
[ -z "${TASK_DIR:-}" ] || ARGS+=(--task-dir "$(realpath "$TASK_DIR")")
[ -z "${MAX_EPISODE_S:-}" ] || ARGS+=(--max-episode-s "$MAX_EPISODE_S")
[ -z "${GIVE_UP:-}" ] || ARGS+=(--give-up-after "$GIVE_UP")
[ -z "${RECORD_FRAMES:-}" ] || ARGS+=(--record-frames "$(realpath -m "$RECORD_FRAMES")")
[ -z "${INJECT:-}" ] || { read -r -a KINDS <<<"$INJECT"; ARGS+=(--inject "${KINDS[@]}"); }

mkdir -p "$OUT/logs"
CLAIMS="$(mktemp -d)"
worker() {   # worker <index>: take tasks until none is left
  local w="$1" gpu="${SIM_GPUS[$(($1 % ${#SIM_GPUS[@]}))]}" i task log pid start
  # shellcheck disable=SC2317
  broken() { tail -c +$((start + 1)) "$log" | grep -E 'fail to launch|Narrowphase failed|Cuda context manager error' >/dev/null; }
  # shellcheck disable=SC2317
  stalled() { [ $((SECONDS - began)) -gt 1800 ] && [ -z "$(find "$OUT/episodes/$task" -type f -mmin -30 2>/dev/null | head -1)" ]; }
  cd "$STACK/RoboLab" || return 1
  for i in "${!TASKS[@]}"; do
    mkdir "$CLAIMS/$i" 2>/dev/null || continue
    task="${TASKS[$i]}" log="$OUT/logs/$task.log"
    for _ in 1 2 3; do
      start=$(stat -c %s "$log" 2>/dev/null || echo 0) began=$SECONDS
      CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$STACK/RoboLab:$VOLOAGENT" OMNI_KIT_ACCEPT_EULA=YES "$PY" -u "$ROOT/robolab/run.py" \
        --task "$task" "${ARGS[@]}" --agent-port $((PROXY_PORT + w)) --device cuda:0 --headless \
        --kit_args "--/renderer/multiGpu/enabled=false --/renderer/activeGpu=$gpu" >> "$log" 2>&1 &
      pid=$!
      while kill -0 "$pid" 2>/dev/null && ! broken && ! stalled; do sleep 5; done
      if broken || stalled; then   # a GPU physics failure or a hang: drop what was written since and run again
        find "$OUT/episodes/$task" -name 'ep*.json' -newermt "@$(($(date +%s) - 10))" -delete 2>/dev/null
        kill "$pid" 2>/dev/null; for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
        kill -9 "$pid" 2>/dev/null; wait "$pid"
        echo "restarting $task" >> "$log"
      else
        wait "$pid" && break
      fi
    done
  done
}
WORKER_PIDS=()
for ((w = 0; w < WORKERS; w++)); do worker "$w" & WORKER_PIDS+=($!); sleep 20; done
wait "${WORKER_PIDS[@]}"
rm -rf "$CLAIMS"
python3 "$ROOT/robolab/score.py" "$OUT" | tee "$OUT/summary.txt"
