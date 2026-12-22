#!/usr/bin/env bash
# Run PAT on LIBERO-Plus (10,030 episodes), then print the success rate. The same command again runs the episodes that are missing.
#
#   GPUS=0,1,2,3 OUT=runs/libero-plus bash libero/eval_plus.sh
#
#   PI05             pi0.5 checkpoint (default checkpoints/libero); gs://openpi-assets/checkpoints/pi05_libero is the frozen one
#   VLA_COUNT=n      pi0.5 servers on the tools GPU (default 1);  SLOTS=n  simulators per GPU (default 8)
#   MAX_EPISODES=n   only the first n episodes
#   GPUS, ORCHESTRATOR, VLM_BASE_URL, ALONE, STACK, PORT_BASE: scripts/stack.sh
source "$(dirname "${BASH_SOURCE[0]}")/run.sh"
run_episodes plus
python3 "$ROOT/libero/score.py" "$OUT" | tee "$OUT/summary.txt"
