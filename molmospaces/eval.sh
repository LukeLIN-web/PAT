#!/usr/bin/env bash
# Run PAT on MolmoSpaces-Bench v1, then print the success rates. The same command again continues an interrupted run.
#
#   GPUS=0,1,2,3 OUT=runs/molmospaces bash molmospaces/eval.sh [pick pick_place open close]
#
#   PI05                  pi0.5 checkpoint (default checkpoints/molmospaces); gs://openpi-assets-simeval/pi05_droid_jointpos is the frozen one
#   WORKERS               simulators, all on one GPU (default 16)
#   MAX_EPISODES=n        at most n episodes per task
#   EPISODES=<dir>        <dir>/<task>/benchmark.json instead of the benchmark's episodes
#   RECORD_FRAMES=<dir>   save pi0.5's inputs and actions for training
#   GPUS, ORCHESTRATOR, VLM_BASE_URL, ALONE, STACK, PORT_BASE: scripts/stack.sh
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/stack.sh"
source "$ROOT/molmospaces/env.sh"
BENCH="$MLSPACES_ASSETS_DIR/benchmarks/molmospaces-bench-v1"
declare -A TABLE=([pick]="$BENCH/procthor-10k/FrankaPickDroidMiniBench/FrankaPickDroidMiniBench_json_benchmark_20251231"
                  [pick_place]="$BENCH/procthor-10k/FrankaPickandPlaceDroidMiniBench/FrankaPickandPlaceDroidMiniBench_20260111_json_benchmark"
                  [open]="$BENCH/ithor/FrankaOpenDataGenConfig/FrankaOpenDataGenConfig_20260123_json_benchmark"
                  [close]="$BENCH/ithor/FrankaCloseDataGenConfig/FrankaCloseDataGenConfig_20260123_json_benchmark")
declare -A HORIZON=([pick]=450 [pick_place]=650 [open]=450 [close]=450)   # steps, as in MolmoSpaces' own commands
TASKS=("$@"); [ $# -ge 1 ] || TASKS=(pick pick_place open close)
for t in "${TASKS[@]}"; do
  [ -n "${TABLE[$t]:-}" ] || die "unknown task $t"
  [ -z "${EPISODES:-}" ] || TABLE[$t]="$(realpath -m "$EPISODES")/$t"
  [ -f "${TABLE[$t]}/benchmark.json" ] || die "no ${TABLE[$t]}/benchmark.json"
done
WORKERS="${WORKERS:-16}"
CONFIG=client:PatEvalConfig
[ -z "${RECORD_FRAMES:-}" ] || CONFIG=record:RecordEvalConfig
[ "$ALONE" != 1 ] || CONFIG=client:Pi05EvalConfig

setup_run
ulimit -n "$(ulimit -Hn)"   # MolmoSpaces' pi0.5 client leaves a connection open per house
start_vla pi05_droid_jointpos "${PI05:-$ROOT/checkpoints/molmospaces}"
[ "$ALONE" = 1 ] || start_tools curobo
wait_for vla "$VLA_PORT"
PROXIES=$((WORKERS + 2))   # two spare ones, for proxies that stop answering
[ "$ALONE" = 1 ] || start_proxies "$PROXIES" GRASP_ROBOTIQ_DEPTH_CORRECTION_M=0.0330 -- --check-interval 80 --motion-planner curobo

LEASES="$(mktemp -d)"
unfinished() { "$PY" "$ROOT/molmospaces/unfinished.py" "${TABLE[$1]}/benchmark.json" "$OUT/$1" "$OUT/$1/unfinished/benchmark.json" "${@:2}"; }
for t in "${TASKS[@]}"; do
  left="$(unfinished "$t" ${MAX_EPISODES:+"$MAX_EPISODES"})" || die "cannot read $OUT/$t"
  [ "$left" != 0 ] || continue
  echo "$t: $left episodes to run, log in $OUT/services/$t.log"
  simulate "$t" "${SIM_GPUS[0]}" TASK_NAME="$t" PI05_PORT="$VLA_PORT" VOLOAGENT="$VOLOAGENT" LEASE_DIR="$LEASES" \
    PROXY_PORTS="$PROXY_PORT-$((PROXY_PORT + PROXIES - 1))" ${RECORD_FRAMES:+RECORD_FRAMES="$(realpath -m "$RECORD_FRAMES")"} -- \
    molmo_spaces/evaluation/eval_main.py "$CONFIG" --benchmark_dir "$OUT/$t/unfinished" --task_horizon_steps "${HORIZON[$t]}" \
    --output_dir "$OUT/$t" --num_workers "$WORKERS" --no_wandb
  [ -n "${MAX_EPISODES:-}" ] || left="$(unfinished "$t")"
  [ -n "${MAX_EPISODES:-}" ] || [ "$left" = 0 ] || echo "$t: $left episodes are missing, run the same command again"
done
rm -rf "$LEASES"
"$PY" "$ROOT/molmospaces/score.py" "$OUT" | tee "$OUT/summary.txt"
