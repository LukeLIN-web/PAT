"""One worker of eval_plus.sh, eval_max.sh and collect.sh: run its share of the episodes, each in its own process.

  python libero/run.py <plus | max> --stack envs --out <OUT> --port P --shard 0/8 [--alone] [--record-frames] [--tasks FILE] [--max-episodes N]

Writes <OUT>/episodes/<id>/result.json, and skips an episode that has one.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from libero_max.manifest import load_manifest
from summarize_cosmos_paired_smoke import classify_persistent_pair

HERE = Path(__file__).resolve().parent
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
EPISODE_TIMEOUT_S = 3600
FAILURES_IN_A_ROW = 3


def plus_tasks(stack, path):
    if path:
        tasks = json.loads(path.read_text())
    else:
        table = json.loads((stack / "LIBERO-plus/libero/libero/benchmark/task_classification.json").read_text())
        tasks = [{"id": f"{suite}__{t['id']:04d}", "suite": suite, "category": t["category"], "task": t["name"]}
                 for suite in SUITES for t in table[suite]]
    return sorted(tasks, key=lambda t: hashlib.sha256(t["id"].encode()).hexdigest())   # mixes the suites and categories


def episode_env(stack, implementation):
    """The environment of an episode, with the LIBERO that `implementation` (plus or pro) names."""
    libero = {"plus": "LIBERO-plus", "pro": "LIBERO-PRO"}[implementation]
    return {**os.environ, "LIBERO_CONFIG_PATH": str(stack / "libero_config" / implementation),
            "PYTHONPATH": f"{stack / 'LIBERO-MAX/src'}:{stack / libero}"}


def run_episode(args, env, script, directory, *options):
    log = directory / f"{'-'.join([script, *options])}.log"
    command = [sys.executable, str(HERE / f"{script}_episode.py"), str(directory), *options, "--port", str(args.port)]
    command += ["--alone"] * args.alone + ["--record-frames"] * args.record_frames
    with log.open("w") as out:
        code = subprocess.run(command, env=env, cwd=directory, stdout=out, stderr=subprocess.STDOUT, timeout=EPISODE_TIMEOUT_S).returncode
    if code:
        raise RuntimeError(f"exit code {code}, see {log}")


def run_plus(args, task, directory):
    (directory / "task.json").write_text(json.dumps(task))
    run_episode(args, episode_env(args.stack, "plus"), "plus", directory)


def run_max(args, case, directory):
    """The Base episode, then the Dynamic one, which must match it up to the event."""
    (directory / "case.json").write_text(json.dumps(case))
    env = episode_env(args.stack, "pro" if "substrate_variant" in case else "plus")
    traces = []
    for track in ("base", "dynamic"):
        trace = directory / f"{track}.jsonl"
        trace.unlink(missing_ok=True)
        run_episode(args, env, "max", directory, track)
        traces.append(json.loads(trace.read_text()))
    classify_persistent_pair(*traces)
    base, dynamic = (trace["success"] for trace in traces)
    (directory / "result.json").write_text(json.dumps({"id": case["case_id"], "base": base, "dynamic": dynamic}) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("benchmark", choices=("plus", "max"))
    parser.add_argument("--stack", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--shard", required=True, metavar="I/N")
    parser.add_argument("--alone", action="store_true", help="the port is pi0.5's")
    parser.add_argument("--record-frames", action="store_true")
    parser.add_argument("--tasks", type=Path, help="libero/collect_tasks.py's output instead of LIBERO-Plus")
    parser.add_argument("--max-episodes", type=int, help="only the first N of all shards")
    args = parser.parse_args()
    if args.benchmark == "plus":
        run, episodes = run_plus, [(t["id"], t) for t in plus_tasks(args.stack, args.tasks)]
    else:
        manifest = load_manifest(args.stack / "LIBERO-MAX/benchmark/lite/libero_max_lite.json")
        run, episodes = run_max, [(c["case_id"], c) for c in manifest["cases"]]
    index, count = map(int, args.shard.split("/"))
    failed = 0
    for name, episode in episodes[:args.max_episodes][index::count]:
        directory = args.out / "episodes" / name
        if (directory / "result.json").exists():
            continue
        directory.mkdir(parents=True, exist_ok=True)
        try:
            run(args, episode, directory)
            failed = 0
            print(name, (directory / "result.json").read_text().strip(), flush=True)
        except (RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
            failed += 1
            print(f"{name} failed: {error}", flush=True)
            if failed == FAILURES_IN_A_ROW:
                sys.exit(f"{failed} episodes in a row failed")


if __name__ == "__main__":
    main()
