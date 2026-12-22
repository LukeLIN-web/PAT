# shellcheck shell=bash
# Sourced by ladder/eval_*.sh: run LADDER's own scripts/eval.sh on every simulator GPU and print LADDER's scores.
# shellcheck source=../scripts/stack.sh
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/stack.sh"
LADDER="$STACK/ladder"
[ -x "$LADDER/scripts/eval.sh" ] || die "no LADDER in $LADDER, run scripts/setup_ladder.sh"

read_tasks() {   # read_tasks <suite> <all | task ...>: fill TASKS, use at most one simulator GPU per task
  local suite="$1"; shift
  if [ "$1" = all ]; then mapfile -t TASKS < "$LADDER/scripts/tasks/$suite.txt"; else TASKS=("$@"); fi
  SIM_GPUS=("${SIM_GPUS[@]:0:${#TASKS[@]}}")
}

start_ladder() {   # start_ladder <suite> <k> [VAR=value ...] -- <system argument ...>: every n-th task, from the k-th, on the k-th of n simulator GPUs
  local suite="$1" k="$2" i part=(); shift 2
  local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  for ((i = k; i < ${#TASKS[@]}; i += ${#SIM_GPUS[@]})); do part+=("${TASKS[$i]}"); done
  serve "ladder$k" "${SIM_GPUS[$k]}" "$LADDER" PATH="$STACK/ladder_env/bin:$PATH" "${envs[@]}" -- \
    scripts/eval.sh --suite "$suite" "$@" --task "${part[@]}" --output "$OUT/part$k"
}

finish_ladder() {   # wait for every part, then print the success rate
  local k rc=0
  for k in "${!SIM_GPUS[@]}"; do
    wait "${PIDS[ladder$k]}" || { rc=1; echo "part $k failed, see $OUT/services/ladder$k.log" >&2; }
  done
  "$STACK/ladder_env/bin/python" "$LADDER/scripts/leaderboard.py" package --results "$OUT"/part* --out "$OUT/leaderboard" \
    | grep ' success ' | tee "$OUT/summary.txt"
  return "$rc"
}
