#!/usr/bin/env bash
# Collect pi0.5 training data on MolmoSpaces Open and Close: sample episodes in the training houses, run PAT with the
# frozen pi0.5 on them, keep the successes pi0.5 acted alone. The same command again continues an interrupted run.
#
#   GPUS=0,1,2,3 OUT=runs/molmospaces-collect bash molmospaces/collect.sh
#
#   SAMPLE_ARGS   arguments of molmospaces/sample_episodes.py, e.g. "--houses 1 2 --samples-per-house 4 --episodes 2 --workers 2"
#   PI05          pi0.5 checkpoint (default the frozen gs://openpi-assets-simeval/pi05_droid_jointpos)
#   the other variables of molmospaces/eval.sh
# Writes OUT/episodes, OUT/runs, OUT/frames and OUT/kept/manifest.jsonl.
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/stack.sh"
source "$ROOT/molmospaces/env.sh"
OUT="$(realpath -m "${OUT:?set OUT to the output dir}")"
: "${GPUS:?set GPUS, see scripts/stack.sh}"
mkdir -p "$OUT/services"
read -r -a SAMPLE_ARGS <<<"${SAMPLE_ARGS:-}"
for t in open close; do
  [ -f "$OUT/episodes/$t/done" ] || {
    simulate "sample_$t" "${GPUS##*,}" -- "$ROOT/molmospaces/sample_episodes.py" "$t" --out "$OUT/episodes" "${SAMPLE_ARGS[@]}"
    touch "$OUT/episodes/$t/done"
  }
done
export PI05="${PI05:-gs://openpi-assets-simeval/pi05_droid_jointpos}" EPISODES="$OUT/episodes" RECORD_FRAMES="$OUT/frames"
OUT="$OUT/runs" bash "$ROOT/molmospaces/eval.sh" open close || exit 1
"$PY" "$ROOT/molmospaces/kept_episodes.py" "$OUT/frames" --out "$OUT/kept"
