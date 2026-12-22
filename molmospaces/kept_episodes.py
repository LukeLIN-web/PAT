"""List the recorded episodes to train pi0.5 on: successful, acted by pi0.5 alone, no grasp or place tool started.

  python molmospaces/kept_episodes.py <frames> --out <dir>

<frames> is the RECORD_FRAMES of molmospaces/eval.sh. Writes <dir>/manifest.jsonl, a row per kept episode, for
executor/train_droid.py to-lerobot --manifest <dir>/manifest.jsonl --frames <frames>.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

TOOL_EVENTS = {"failure_recovery", "tool_target", "grasp_tool_done", "grasp_tool_failed", "place_tool_invoked", "place_tool_done", "place_tool_failed"}


def segments(steps, prompts):
    """[[first step, last step + 1, prompt], ...] over runs of consecutive steps with one prompt."""
    out = []
    for step, prompt in zip(steps.tolist(), prompts.tolist()):
        if out and out[-1][1] == step and out[-1][2] == prompt:
            out[-1][1] = step + 1
        else:
            out.append([step, step + 1, prompt])
    return out


def kept(episode):
    """The episode's segments, None if it is left out."""
    gate = json.loads((episode / "gate.json").read_text())
    if not gate["ok"]:
        return None
    events = Path(gate["orchestrator_log_dir"], "rewrites.jsonl").read_text().splitlines()
    if any(json.loads(e)["type"] in TOOL_EVENTS for e in events):
        return None
    with np.load(episode / "frames.npz") as f:
        if not (np.isfinite(f["joint_position"]).all() and np.isfinite(f["action"]).all() and (f["source"] == "pi05").all()):
            return None
        return segments(f["t"], f["prompt"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("frames", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    counts = collections.defaultdict(collections.Counter)
    with open(args.out / "manifest.jsonl", "w") as manifest:
        for gate in sorted(args.frames.glob("*/house*/*/gate.json")):
            key = gate.parent.relative_to(args.frames)
            task, count = key.parts[0], counts[key.parts[0]]
            count["episodes"] += 1
            if segs := kept(gate.parent):
                manifest.write(json.dumps({"key": key.as_posix(), "task": task, "segments": segs}) + "\n")
                count["kept"] += 1
                count["frames"] += sum(t1 - t0 for t0, t1, _ in segs)
    for task, count in counts.items():
        print(f"{task}: kept {count['kept']} of {count['episodes']} episodes, {count['frames']} frames")


if __name__ == "__main__":
    main()
