#!/usr/bin/env bash
# Collect pi0.5 training data on LIBERO: run PAT with the frozen pi0.5 on new LIBERO-Plus instances (camera viewpoints, robot initial
# states, sensor noise) and save the frames of the kept episodes, the successes in which pi0.5 took every action. Every frame carries
# the subgoal pi0.5 was given. The same command again runs the episodes that are missing.
#
#   GPUS=0,1,2,3 OUT=runs/libero-collect bash libero/collect.sh
#
#   PI05   pi0.5 checkpoint (default the frozen gs://openpi-assets/checkpoints/pi05_libero)
#   the other variables of libero/eval_plus.sh
# Writes OUT/tasks.json and OUT/episodes/<id>/{result.json, frames.npz}.
PI05="${PI05:-gs://openpi-assets/checkpoints/pi05_libero}"
source "$(dirname "${BASH_SOURCE[0]}")/run.sh"
OUT="$(realpath -m "${OUT:?set OUT to the output dir}")"
"$PY" "$ROOT/libero/collect_tasks.py" "$STACK/LIBERO-plus" "$OUT/tasks.json" || exit 1
run_episodes plus --tasks "$OUT/tasks.json" --record-frames
python3 "$ROOT/libero/score.py" "$OUT" | tee "$OUT/summary.txt"
