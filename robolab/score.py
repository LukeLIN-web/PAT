"""Success rates of a robolab/eval.sh run: python robolab/score.py <OUT> [<OUT> ...]

Several outputs are pooled. RoboVoLo's Overall is the mean over its four suites; "unseen" leaves out the orchestrator's training tasks.
"""

import collections
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
TRAINING = set((ROOT / "configs/robolab_train_tasks.txt").read_text().split())


def rate(episodes):
    n = len(episodes)
    k = sum(e["success"] for e in episodes)
    return f"{100 * k / n:.1f}% ({k}/{n})"


def main():
    outs = [pathlib.Path(p) for p in sys.argv[1:]]
    if not outs:
        sys.exit(__doc__)
    stack = pathlib.Path(os.environ.get("STACK", ROOT / "envs"))
    tasks_json = stack / "RoboVoLo/tasks.json"
    suite = {t["description"]: t["category_name"].split(" - ")[0] for t in json.loads(tasks_json.read_text())} if tasks_json.exists() else {}
    episodes = [json.loads(p.read_text()) for out in outs for p in sorted(out.glob("episodes/*/ep*.json"))]
    if not episodes:
        sys.exit(f"no episodes under {', '.join(map(str, outs))}")
    robovolo, robolab = [e for e in episodes if e["task"] in suite], [e for e in episodes if e["task"] not in suite]
    if robovolo:
        by_suite = collections.defaultdict(list)
        for e in robovolo:
            by_suite[suite[e["task"]]].append(e)
        for name, eps in sorted(by_suite.items()):
            print(f"RoboVoLo {name}: {rate(eps)}")
        mean = sum(sum(e["success"] for e in eps) / len(eps) for eps in by_suite.values()) / len(by_suite)
        print(f"RoboVoLo Overall: {100 * mean:.1f}%")
    if robolab:
        print(f"RoboLab all: {rate(robolab)}")
        unseen = [e for e in robolab if e["task"] not in TRAINING]
        if unseen and len(unseen) < len(robolab):
            print(f"RoboLab unseen: {rate(unseen)}")


if __name__ == "__main__":
    main()
