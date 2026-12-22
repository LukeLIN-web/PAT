"""Success rates of a domino/eval.sh run: python domino/score.py <OUT>"""
import collections
import json
import pathlib
import sys

tasks = collections.defaultdict(list)
for path in sorted(pathlib.Path(sys.argv[1]).glob("episodes/*/*.json")):
    tasks[path.parent.name].append(json.loads(path.read_text())["success"])
if not tasks:
    sys.exit(f"no episodes under {sys.argv[1]}")
for name, episodes in [*tasks.items(), ("DOMINO", sum(tasks.values(), []))]:
    print(f"{name}: {100 * sum(episodes) / len(episodes):.1f}% ({sum(episodes)}/{len(episodes)})")
