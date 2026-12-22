"""Success rates of a run of eval_plus.sh, eval_max.sh or collect.sh: python libero/score.py <OUT>"""
import json
import sys
from pathlib import Path

results = [json.loads(path.read_text()) for path in sorted(Path(sys.argv[1]).glob("episodes/*/result.json"))]
if not results:
    sys.exit(f"no episodes under {sys.argv[1]}")
collected = (Path(sys.argv[1]) / "tasks.json").exists()
if "base" in results[0]:
    rows = {"LIBERO-MAX Lite Base": [r["base"] for r in results], "LIBERO-MAX Lite Dynamic": [r["dynamic"] for r in results]}
elif collected:
    rows = {"collection": [r["success"] for r in results], "kept": [r["kept"] for r in results]}
else:
    rows = {"LIBERO-Plus": [r["success"] for r in results]}
for name, successes in rows.items():
    print(f"{name}: {100 * sum(successes) / len(successes):.1f}% ({sum(successes)}/{len(successes)})")
expected = 800 if "base" in results[0] else 10030
if not collected and len(results) < expected:
    print(f"{len(results)} of {expected} episodes are done")
