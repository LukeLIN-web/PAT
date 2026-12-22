"""Write the episodes a run still lacks: python molmospaces/unfinished.py <benchmark.json> <task dir> <new benchmark.json> [<at most>]

Whole houses are left out once all their episodes are saved. Prints how many episodes were written.
"""
import collections
import json
import sys
from pathlib import Path

from score import houses

episodes = json.loads(Path(sys.argv[1]).read_text())
wanted = collections.Counter(e["house_index"] for e in episodes)
saved = houses(Path(sys.argv[2]))
left = [e for e in episodes if len(saved.get(e["house_index"], [])) < wanted[e["house_index"]]]
left = left[: int(sys.argv[4])] if len(sys.argv) > 4 else left
out = Path(sys.argv[3])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(left))
print(len(left))
