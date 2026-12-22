"""Success rates of a molmospaces/eval.sh run: python molmospaces/score.py <OUT>

An episode is a success if the task's success check held at any step. Average is the mean over the four tasks.
"""
import sys
from pathlib import Path

import h5py

TASKS = ("pick", "pick_place", "open", "close")


def successes(house_dir):
    """Success of every episode saved in a house_<h> directory."""
    out = []
    for path in sorted(house_dir.glob("trajectories*.h5")):
        try:
            with h5py.File(path, "r") as f:
                out += [bool(f[k]["success"][:].any()) for k in f if k.startswith("traj_")]
        except OSError:   # cut off while it was written
            pass
    return out


def houses(task_dir):
    """{house: its episodes' successes}, from the run that got furthest in the house."""
    best = {}
    for d in sorted(task_dir.glob("*EvalConfig/*/house_*")):
        house, got = int(d.name.removeprefix("house_")), successes(d)
        if len(got) >= len(best.get(house, [])):
            best[house] = got
    return best


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    rates = {}
    for task in TASKS:
        episodes = [s for got in houses(Path(sys.argv[1], task)).values() for s in got]
        if episodes:
            rates[task] = 100 * sum(episodes) / len(episodes)
            print(f"{task}: {rates[task]:.1f}% ({sum(episodes)}/{len(episodes)})")
    if len(rates) == len(TASKS):
        print(f"Average: {sum(rates.values()) / len(rates):.1f}%")


if __name__ == "__main__":
    main()
