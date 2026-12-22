# shellcheck shell=bash
# Shared services of every benchmark, sourced by <benchmark>/eval.sh.
#
#   GPUS=<orchestrator>,<Molmo2>,<tools>,<simulator>[,<simulator> ...]
#       CUDA indices, 48 GB each; "tools" holds pi0.5, GraspGen, SAM3 and cuRobo. With VLM_BASE_URL set,
#       leave out <orchestrator>; with ALONE=1 give <tools>,<simulator> ...
#   ORCHESTRATOR   local dir of the orchestrator weights (default checkpoints/orchestrator)
#   VLM_BASE_URL, VLM_MODEL, VLM_API_KEY   use an OpenAI-compatible server as the orchestrator instead
#   ALONE=1        run pi0.5 without the orchestrator
#   STACK          where scripts/setup.sh put the environments (default envs/)
#   PORT_BASE      first port (default 18000)
#   HF_TOKEN       read access to facebook/sam3
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STACK="$(realpath -m "${STACK:-$ROOT/envs}")"
VOLOAGENT="$ROOT/third_party/VoLoAgent"
VLLM_BIN="${VLLM_BIN:-$STACK/vllm/bin}"
CUDA_HOME="$(realpath -m "${CUDA_HOME:-/usr/local/cuda}")"; export -n CUDA_HOME
export HF_HUB_CACHE="${HF_HUB_CACHE:-$STACK/hf_cache}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$STACK/openpi_cache}"
PORT_BASE="${PORT_BASE:-18000}"
VLA_PORT=$((PORT_BASE + 2)) GRASP_PORT=$((PORT_BASE + 3)) PERCEPTION_PORT=$((PORT_BASE + 4)) PLANNER_PORT=$((PORT_BASE + 5))
ORCHESTRATOR_PORT=$((PORT_BASE + 10)) MOLMO_PORT=$((PORT_BASE + 20)) PROXY_PORT=$((PORT_BASE + 100))
ALONE="${ALONE:-0}"

die() { echo "ERROR: $*" >&2; exit 1; }

declare -A PIDS=()
descendants() { local p; for p in $(pgrep -P "$1"); do echo "$p"; descendants "$p"; done; }
stop_services() {   # everything this script started, its simulators included
  trap - EXIT
  local pids pid
  mapfile -t pids < <(descendants $$)
  for pid in "${PIDS[@]}"; do pids+=("-$pid"); done
  [ ${#pids[@]} -gt 0 ] || return 0
  kill -- "${pids[@]}" 2>/dev/null
  for _ in $(seq 1 30); do
    kill -0 -- "${pids[@]}" 2>/dev/null || return 0   # fails once none of them is left
    sleep 1
  done
  kill -9 -- "${pids[@]}" 2>/dev/null
}
trap stop_services EXIT
trap 'stop_services; exit 1' INT TERM

serve() {   # serve <name> <gpu> <cwd> [VAR=value ...] -- <command ...>
  local name="$1" gpu="$2" dir="$3"; shift 3
  local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  ( cd "$dir" && exec setsid env CUDA_VISIBLE_DEVICES="$gpu" "${envs[@]}" "$@" ) > "$OUT/services/$name.log" 2>&1 < /dev/null &
  PIDS[$name]=$!
}
wait_for() {   # wait_for <name> <url or port> [pattern]
  local name="$1" at="$2" pattern="${3:-}"
  for _ in $(seq 1 360); do
    if [ -n "$pattern" ]; then curl -s -m 5 "$at" | grep "$pattern" >/dev/null && { echo "$name is up"; return; }
    else ss -Hltn "sport = :$at" | grep . >/dev/null && { echo "$name is up"; return; }; fi
    kill -0 "${PIDS[$name]}" 2>/dev/null || { tail -n 20 "$OUT/services/$name.log" >&2; die "$name exited, see $OUT/services/$name.log"; }
    sleep 5
  done
  die "$name did not come up, see $OUT/services/$name.log"
}

setup_run() {   # setup_run [no-tools]: read GPUS, make OUT, check the ports; with no-tools GPUS is <orchestrator>,<simulator>[,...]
  OUT="$(realpath -m "${OUT:?set OUT to the output dir}")"
  IFS=, read -r -a SIM_GPUS <<<"${GPUS:?set GPUS, see scripts/stack.sh}"
  ORCHESTRATOR_GPU="" MOLMO_GPU="" TOOL_GPU=""
  if [ "$ALONE" != 1 ]; then
    if [ -z "${VLM_BASE_URL:-}" ]; then
      ORCHESTRATOR="$(realpath -m "${ORCHESTRATOR:-$ROOT/checkpoints/orchestrator}")"
      [ -f "$ORCHESTRATOR/config.json" ] || die "no orchestrator weights in $ORCHESTRATOR"
      ORCHESTRATOR_GPU="${SIM_GPUS[0]}"; SIM_GPUS=("${SIM_GPUS[@]:1}")
      VLM_BASE_URL="http://127.0.0.1:$ORCHESTRATOR_PORT/v1" VLM_MODEL=orchestrator VLM_API_KEY=EMPTY
    fi
    : "${VLM_MODEL:?set VLM_MODEL with VLM_BASE_URL}" "${VLM_API_KEY:=EMPTY}"
    [ "${1:-}" = no-tools ] || { MOLMO_GPU="${SIM_GPUS[0]:-}"; SIM_GPUS=("${SIM_GPUS[@]:1}"); }
  fi
  export -n VLM_API_KEY
  [ "${1:-}" = no-tools ] || { TOOL_GPU="${SIM_GPUS[0]:-}"; SIM_GPUS=("${SIM_GPUS[@]:1}"); }
  [ ${#SIM_GPUS[@]} -ge 1 ] || die "GPUS=$GPUS leaves no GPU for the simulator, see scripts/stack.sh"
  local busy
  busy="$(ss -Hltn "sport >= :$PORT_BASE and sport < :$((PORT_BASE + 200))")"
  [ -z "$busy" ] || die "ports $PORT_BASE-$((PORT_BASE + 199)) are in use, set PORT_BASE"
  mkdir -p "$OUT/services"
}

start_vla() {   # start_vla <openpi config> <checkpoint dir> [gpu] [name] [port]
  local config="$1" dir="$2" gpu="${3:-$TOOL_GPU}" name="${4:-vla}" port="${5:-$VLA_PORT}"
  case "$dir" in *://*) ;; *) dir="$(realpath "$dir")" || exit 1 ;; esac
  serve "$name" "$gpu" "$STACK/openpi" XLA_PYTHON_CLIENT_MEM_FRACTION="${VLA_MEM:-0.45}" -- \
    "$STACK/openpi/.venv/bin/python" "${VLA_SERVE:-scripts/serve_policy.py}" --port "$port" \
    policy:checkpoint --policy.config="$config" --policy.dir="$dir"
}

start_orchestrator() {   # start_orchestrator [vllm serve argument ...]: nothing to do with VLM_BASE_URL set
  [ -n "$ORCHESTRATOR_GPU" ] || return 0
  serve orchestrator "$ORCHESTRATOR_GPU" "$HOME" CUDA_HOME="$CUDA_HOME" VLLM_BIN="$VLLM_BIN" -- \
    bash "$ROOT/orchestrator/serve.sh" "$ORCHESTRATOR" --served-model-name orchestrator --port "$ORCHESTRATOR_PORT" \
    --host 127.0.0.1 --gpu-memory-utilization "${ORCHESTRATOR_MEM:-0.9}" "$@"
}
wait_for_orchestrator() { [ -z "$ORCHESTRATOR_GPU" ] || wait_for orchestrator "$VLM_BASE_URL/models" '"orchestrator"'; }

start_tools() {   # start_tools [curobo]: the orchestrator, Molmo2, GraspGen, SAM3 and, with curobo, the planner
  start_orchestrator
  serve molmo "$MOLMO_GPU" "$HOME" CUDA_HOME="$CUDA_HOME" PATH="$VLLM_BIN:$CUDA_HOME/bin:$PATH" -- \
    vllm serve allenai/Molmo2-8B --port "$MOLMO_PORT" --host 127.0.0.1 --gpu-memory-utilization "${MOLMO_MEM:-0.5}" \
    --max-model-len 4096 --limit-mm-per-prompt '{"image": 1, "video": 0}' --trust-remote-code
  serve grasp "$TOOL_GPU" "$STACK/GraspGen" PYTHONPATH="$VOLOAGENT" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 -- \
    "$STACK/GraspGen/.venv/bin/python" -m vlm_orchestrator.grasp.server \
    --gripper-config "$STACK/GraspGenModels/checkpoints/graspgen_franka_panda.yml" --host 127.0.0.1 --port "$GRASP_PORT"
  serve perception "$TOOL_GPU" "$HOME" -- \
    "$STACK/tools/bin/python" -m vlm_orchestrator.grasp.server --host 127.0.0.1 --port "$PERCEPTION_PORT" --enable-sam3
  wait_for_orchestrator
  wait_for molmo "http://127.0.0.1:$MOLMO_PORT/v1/models" Molmo2
  wait_for grasp "http://127.0.0.1:$GRASP_PORT/health" '"graspgen"'
  wait_for perception "http://127.0.0.1:$PERCEPTION_PORT/health" '"sam3"'
  [ "${1:-}" = curobo ] || return 0
  serve planner "$TOOL_GPU" "$HOME" -- \
    "$STACK/tools/bin/python" -m vlm_orchestrator.grasp.server --host 127.0.0.1 --port "$PLANNER_PORT" --enable-curobo
  wait_for planner "http://127.0.0.1:$PLANNER_PORT/health" '"curobo"'
}

start_proxies() {   # start_proxies <count> [VAR=value ...] -- [orchestrator argument ...]: ports PROXY_PORT ...; ALONE=1 passes requests through
  local count="$1" i; shift
  local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  local args=(--mode passthrough)
  [ "$ALONE" = 1 ] || args=(--mode subgoal --failure-monitor vlm --recovery-mode replan_tools --grasp-seg-mode sam3
    --place-seg-mode molmo_point --vlm-model "$VLM_MODEL" --vlm-base-url "$VLM_BASE_URL" "$@")
  for ((i = 0; i < count; i++)); do
    VLM_API_KEY="${VLM_API_KEY:-}" serve "proxy$i" "" "$HOME" "${envs[@]}" PYTHONPATH="$VOLOAGENT" \
      GRASP_SERVER_HOST=127.0.0.1 GRASP_SERVER_PORT="$GRASP_PORT" PERCEPTION_SERVER_URL="http://127.0.0.1:$PERCEPTION_PORT" \
      PLANNER_SERVER_URL="http://127.0.0.1:$PLANNER_PORT" MOLMO_BASE_URL="http://127.0.0.1:$MOLMO_PORT/v1" MOLMO_MODEL=allenai/Molmo2-8B \
      VLM_MODEL="${VLM_MODEL:-}" VLM_BASE_URL="${VLM_BASE_URL:-}" -- \
      "$STACK/orchestrator/bin/python" -m vlm_orchestrator.cli --vla-host 127.0.0.1 --vla-port $((VLA_PORT + (${VLA_COUNT:-1} > 1 ? 30 + i % ${VLA_COUNT:-1} : 0))) \
      --host 127.0.0.1 --port $((PROXY_PORT + i)) "${args[@]}" --log-dir "$OUT/orchestrator/$(date +%m%d-%H%M%S)-$i" --robolab-output-dir "" --verbose
  done
  for ((i = 0; i < count; i++)); do wait_for "proxy$i" $((PROXY_PORT + i)); done
}
