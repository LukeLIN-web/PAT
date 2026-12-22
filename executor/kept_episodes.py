"""Pick the successful RoboLab episodes in which pi0.5 took every action, and label each step with the subgoal pi0.5 was given.

  envs/RoboLab/.venv/bin/python executor/kept_episodes.py <OUT of robolab/eval.sh> [<OUT> ...] --out <dir>

Writes <dir>/manifest.jsonl, a line per kept episode: {"key": "<name of OUT>/<Task>/ep<run>", "task", "run", "steps",
"segments": [[first step, last step + 1, subgoal], ...]}, and <dir>/excluded.jsonl, the other successes with the reason.
"""

import argparse
import collections
import json
import pathlib

import h5py
import numpy as np

CHUNK = 8   # control steps per request, as in robolab/run.py
TOOL_EVENTS = {"failure_recovery", "tool_target", "grasp_tool_done", "grasp_tool_failed", "place_tool_invoked",
               "place_tool_done", "place_tool_failed"}
SAME_SUBGOAL = {"recycle_rejected", "replan_failed", "recycle_vlm_error", "recycle_parse_error"}


class Skip(Exception):
    pass


def log_dir(out, ep):
    """The episode's proxy log dir, also when OUT was moved."""
    p = pathlib.PurePath(ep["agent_log_dir"]).parts
    return out.joinpath("orchestrator", *p[len(p) - p[::-1].index("orchestrator"):])


def subgoal_per_request(rewrites, base, replies):
    """The subgoal each request sent to pi0.5, and the final plan. `base`: the proxy's request count at the episode's start."""
    at, plan, idx, k = {}, None, 0, 0
    for r in rewrites:
        if r["type"] == "decompose":
            plan = r["subgoals"]
        elif r["type"] == "vlm_detect":   # a check; its decision holds from the same request on
            if not k < r["step_count"] - base < replies or (r["subgoal_idx"], r["subgoal"]) != (idx, plan[idx]):
                raise Skip("log mismatch")
            k = r["step_count"] - base
            if r["action"] == "next" and idx < len(plan) - 1:
                idx += 1
        elif r["type"] == "recycle":      # a new plan
            plan, idx = r["new_subgoals"], 0
        elif r["type"] not in SAME_SUBGOAL:
            raise Skip("log mismatch")
        at[k] = plan[idx]
    out = []
    for k in range(replies):
        out.append(at[k] if k in at else out[-1])
    return out, plan


def segments(ep, subgoals):
    segs = []
    for t in range(ep["steps"]):
        subgoal = subgoals[t // CHUNK]
        if segs and segs[-1][2] == subgoal:
            segs[-1][1] = t + 1
        else:
            segs.append([t, t + 1, subgoal])
    return segs


def label(out, ep_file, ep):
    d = log_dir(out, ep)
    rewrites = [json.loads(line) for line in (d / "rewrites.jsonl").read_text().splitlines()]
    if {r["type"] for r in rewrites} & TOOL_EVENTS:
        raise Skip("a tool ran")
    meta = json.loads((d / "metadata.json").read_text())
    if "infer_count" not in meta or [r["type"] for r in rewrites].count("decompose") != 1 or -(-ep["steps"] // CHUNK) != ep["replies"]:
        raise Skip("log mismatch")
    subgoals, plan = subgoal_per_request(rewrites, meta["infer_count"] - ep["replies"], ep["replies"])
    if plan != meta["subgoals"]:
        raise Skip("log mismatch")
    with h5py.File(ep_file.parent / f"run_{ep['run']}.hdf5") as f:
        actions, joints = f["data/demo_0/actions"][:], f["data/demo_0/states/articulation/robot/joint_position"][:]
    if not (np.isfinite(actions).all() and np.isfinite(joints).all()):
        raise Skip("the simulation diverged")
    if len(actions) != ep["steps"]:
        raise Skip("log mismatch")
    return dict(task=ep["task"], run=ep["run"], steps=ep["steps"], segments=segments(ep, subgoals))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=pathlib.Path, metavar="OUT")
    ap.add_argument("--out", required=True, type=pathlib.Path, metavar="DIR")
    args = ap.parse_args()
    kept, excluded = [], []
    for out in (p.resolve() for p in args.runs):
        for ep_file in sorted(out.glob("episodes/*/ep*.json")):
            ep = json.loads(ep_file.read_text())
            if not ep["success"]:
                continue
            key = f"{out.name}/{ep['task']}/{ep_file.stem}"
            try:
                kept.append(dict(key=key, **label(out, ep_file, ep)))
            except Skip as e:
                excluded.append(dict(key=key, reason=str(e)))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("manifest", kept), ("excluded", excluded)):
        (args.out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(kept) + len(excluded)} successes: kept {len(kept)} episodes, {sum(r['steps'] for r in kept)} steps")
    for reason, n in collections.Counter(r["reason"] for r in excluded).most_common():
        print(f"  left out, {reason}: {n}")


if __name__ == "__main__":
    main()
