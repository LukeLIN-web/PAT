"""Write the bootstrapping round's tasks: new LIBERO-Plus instances, none of them in LIBERO-Plus.

  python libero/collect_tasks.py <LIBERO-plus checkout> <tasks.json>

LIBERO-Plus reads a perturbation from the task's name, <task>_view_<h>_<v>_<scale>_<rh>_<rv>_initstate_<n>[_noise_<m>]. Every camera and
robot task of LIBERO-Plus gives one new instance: the camera moves by 5 degrees along h or v, the robot starts from another of its
500 initial states. For the noise, every pair of a task and one of the 50 noises that LIBERO-Plus does not use is taken.
"""
import ast
import json
import random
import re
import sys
from pathlib import Path

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
CAMERA, ROBOT, NOISE = "Camera Viewpoints", "Robot Initial States", "Sensor Noise"
NAME = re.compile(r"^(.*)_view_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_initstate_\d+(?:_noise_\d+)?$")
CAMERA_STEPS = ((5, 0), (-5, 0), (0, 5), (0, -5))
ROBOT_STATES = range(1, 501)
NOISES = range(1, 51)


def task_name(base, h=0, v=0, scale=100, rh=0, rv=0, state=0, noise=None):
    name = f"{base}_view_{h % 360}_{v % 360}_{scale}_{rh}_{rv}_initstate_{state}"
    return name if noise is None else f"{name}_noise_{noise}"


def new_instances(category, templates, used, rng):
    """New names in the order of LIBERO-Plus's own `templates`; they are added to `used`."""
    if category == NOISE:
        bases = dict.fromkeys(template[0] for template in templates)
        names = [name for name in (task_name(base, noise=n) for base in bases for n in NOISES) if name not in used]
        rng.shuffle(names)
        used.update(names)
        return names
    names = []
    for base, *view in templates:
        h, v, scale, rh, rv = map(int, view)
        if category == CAMERA:
            candidates = [task_name(base, h + dh, v + dv, scale, rh, rv) for dh, dv in rng.sample(CAMERA_STEPS, len(CAMERA_STEPS))]
        else:
            candidates = [task_name(base, state=n) for n in rng.sample(ROBOT_STATES, len(ROBOT_STATES))]
        name = next(name for name in candidates if name not in used)
        used.add(name)
        names.append(name)
    return names


def main():
    benchmark = Path(sys.argv[1]) / "libero/libero/benchmark"
    table = json.loads((benchmark / "task_classification.json").read_text())
    task_map = ast.literal_eval(ast.parse((benchmark / "libero_suite_task_map.py").read_text()).body[0].value)
    used = {name for names in task_map.values() for name in names} | {task["name"] for suite in table.values() for task in suite}
    tasks = []
    for suite in SUITES:
        names = []
        for category in (CAMERA, ROBOT, NOISE):
            templates = [NAME.match(t["name"]).groups() for t in sorted(table[suite], key=lambda t: t["id"]) if t["category"] == category]
            rng = random.Random(f"libero-plus-collect|{suite}|{category}")
            names += [(category, name) for name in new_instances(category, templates, used, rng)]
        tasks += [{"id": f"collect__{suite}__{i:04d}", "suite": suite, "category": category, "task": name}
                  for i, (category, name) in enumerate(names, 1)]
    out = Path(sys.argv[2])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(tasks, indent=1) + "\n")
    print(f"{len(tasks)} tasks in {out}")


if __name__ == "__main__":
    main()
