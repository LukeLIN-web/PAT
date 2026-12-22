#!/usr/bin/env bash
# Run PAT on LIBERO-MAX Lite (800 pairs of a Base and a Dynamic episode), then print the success rate of both tracks.
# The same command again runs the pairs that are missing.
#
#   GPUS=0,1,2,3 OUT=runs/libero-max bash libero/eval_max.sh
#
#   PI05             pi0.5 checkpoint (default checkpoints/libero); gs://openpi-assets/checkpoints/pi05_libero is the frozen one
#   VLA_COUNT=n      pi0.5 servers on the tools GPU (default 1);  SLOTS=n  simulators per GPU (default 8)
#   MAX_EPISODES=n   only the first n pairs
#   GPUS, ORCHESTRATOR, VLM_BASE_URL, ALONE, STACK, PORT_BASE: scripts/stack.sh
source "$(dirname "${BASH_SOURCE[0]}")/run.sh"
run_episodes max
python3 "$ROOT/libero/score.py" "$OUT" | tee "$OUT/summary.txt"
