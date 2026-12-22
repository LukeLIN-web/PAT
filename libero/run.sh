# shellcheck shell=bash
# Shared by eval_plus.sh, eval_max.sh and collect.sh:
# run_episodes <plus | max> [argument of libero/run.py ...] starts the services and runs the episodes
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/stack.sh"
MAX="$STACK/LIBERO-MAX" PY="$STACK/libero/bin/python"
[ -x "$PY" ] || die "no $PY, run scripts/setup_libero.sh"
PI05="${PI05:-$ROOT/checkpoints/libero}" SLOTS="${SLOTS:-8}" VLA_COUNT="${VLA_COUNT:-1}"

run_episodes() {
  local bench="$1" i gpu egl port workers names=() ports=() egls=() args; shift
  case "$PI05" in *://*) ;; *) PI05="$(realpath "$PI05")"; [ -d "$PI05/params" ] || die "no pi0.5 checkpoint in $PI05" ;; esac
  setup_run
  args=(--stack "$STACK" --out "$OUT" ${MAX_EPISODES:+--max-episodes "$MAX_EPISODES"})
  for ((i = 0; i < VLA_COUNT; i++)); do
    port=$((VLA_PORT + (VLA_COUNT > 1 ? 30 + i : 0))); ports+=("$port")
    serve "vla$i" "$TOOL_GPU" "$STACK/openpi" XLA_PYTHON_CLIENT_PREALLOCATE=false -- \
      "$STACK/openpi/.venv/bin/python" "$MAX/scripts/serve_openpi_deterministic.py" --port "$port" --checkpoint "$PI05"
  done
  [ "$ALONE" = 1 ] || start_tools
  for i in "${!ports[@]}"; do
    wait_for "vla$i" "${ports[$i]}"
    "$PY" "$ROOT/libero/session.py" "${ports[$i]}" > "$OUT/services/warm_up$i.log" 2>&1 || die "pi0.5 did not answer, see $OUT/services/warm_up$i.log"
  done

  workers=$((${#SIM_GPUS[@]} * SLOTS))
  if [ "$ALONE" = 1 ]; then
    args+=(--alone)
  else
    start_proxies "$workers" -- --env libero --prompt-style literal --check-interval 40 --motion-planner linear --no-enable-stack-mode
  fi
  mkdir -p "$OUT/logs"
  for gpu in "${SIM_GPUS[@]}"; do
    egl="$(env -u CUDA_VISIBLE_DEVICES MUJOCO_GL=egl "$PY" "$ROOT/molmospaces/egl_index.py" "$gpu")" || exit 1
    egls+=("$egl")
  done
  set -m   # each worker in its own process group, for stop_services
  for ((i = 0; i < workers; i++)); do
    port=$((PROXY_PORT + i)); [ "$ALONE" != 1 ] || port="${ports[$((i % VLA_COUNT))]}"
    egl="${egls[$((i % ${#egls[@]}))]}"   # robosuite wants the EGL device among the visible CUDA devices
    env CUDA_VISIBLE_DEVICES="$egl" MUJOCO_EGL_DEVICE_ID="$egl" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
      PYTHONPATH="$MAX/src:$MAX/scripts" "$PY" "$ROOT/libero/run.py" "$bench" "${args[@]}" --port "$port" --shard "$i/$workers" "$@" \
      > "$OUT/logs/worker$i.log" 2>&1 < /dev/null &
    names+=("worker$i"); PIDS["worker$i"]=$!
  done
  set +m
  for i in "${names[@]}"; do wait "${PIDS[$i]}" || echo "$i stopped early, see $OUT/logs/$i.log" >&2; done
}
