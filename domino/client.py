"""Run one DOMINO task's fixed episodes; domino/eval.sh starts it from the DOMINO checkout.

  python <PAT>/domino/client.py --task <task> --list <PAT>/domino/episodes/eval/<task>.json --server ws://127.0.0.1:18032 --out <dir>

Writes <out>/episodes/<task>/<seed>.json per episode and skips the episodes already there. With --collect it uses the training
instructions and writes <out>/frames/<task>/<seed>.npz for every successful episode: the camera images, joint states and the
sentence pi0.5 received at each step.
"""
import argparse
import json
import os
import pathlib
import random
import sys
import zlib

import numpy as np

import policy  # before DOMINO's own policy/ directory joins sys.path

sys.path[:0] = ["./", "./policy", "./description/utils", "./script"]
import envs.utils  # noqa: E402
import eval_policy as official  # noqa: E402
from envs.utils.action import ArmTag  # noqa: E402
from episode_manifest import EpisodeManifest  # noqa: E402
from eval_metrics import AggregatedMetrics  # noqa: E402
from test_render import Sapien_TEST  # noqa: E402

TASK_CONFIG = "demo_clean_dynamic"
# their success checks read env.arm_tag, which DOMINO sets only in the expert's run
ARM_TAG_TASKS = {"place_object_scale", "put_object_cabinet"}

TYPES = {"tuple": tuple, "float32": lambda v: np.array(v, np.float32)[()], "float64": lambda v: np.array(v, np.float64)[()]}


def typed(value):
    """The episode lists write tuples and numpy values as {type: value}."""
    kind = next(iter(value), None)
    return TYPES[kind](value[kind]) if kind in TYPES else value


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--task", required=True)
ap.add_argument("--list", required=True, type=pathlib.Path, help="the task's episode list")
ap.add_argument("--server", required=True, help="domino/serve_pi05.py's address")
ap.add_argument("--out", required=True, type=pathlib.Path)
ap.add_argument("--orchestrator", action="store_true", help="PAT; orchestrator/loop.py's environment variables must be set")
ap.add_argument("--collect", action="store_true")
ap.add_argument("--episodes", type=int, help="only the first N of the list")
ap.add_argument("--shard", default="0/1", metavar="I/N", help="only every N-th episode, from the I-th")
cli = ap.parse_args()
if cli.orchestrator:
    from loop import VoloSubgoal

args = official.build_task_args(cli.task, TASK_CONFIG)
episodes = json.loads(cli.list.read_text(), object_hook=typed)  # each start: seed, object names, the moving object's trajectory
results_dir, frames_dir = cli.out / "episodes" / cli.task, cli.out / "frames" / cli.task
results_dir.mkdir(parents=True, exist_ok=True)
if cli.collect:
    frames_dir.mkdir(parents=True, exist_ok=True)
shard, shards = map(int, cli.shard.split("/"))
todo = [e for e in episodes[:cli.episodes][shard::shards] if not (results_dir / f"{e['seed']}.json").exists()]
if not todo:
    sys.exit()

make_box, make_descriptions = envs.utils.create_box, official.generate_episode_descriptions
add_episode = AggregatedMetrics.add_episode
instruction_type = "seen" if cli.collect else "unseen"


def create_box(*a, color=None, **k):
    """A pure black box makes some GPUs' ray tracer fail, so it gets the next darkest colour."""
    return make_box(*a, color=(1 / 255,) * 3 if color is not None and max(color) == 0 else color, **k)


def fixed_instruction(task, infos, _):
    """One sentence per episode, chosen by a hash of the episode, so that it does not depend on what ran before."""
    key = zlib.crc32(json.dumps([task, infos], sort_keys=True, default=str).encode())
    state = random.getstate()
    random.seed(key)
    descriptions = make_descriptions(task, infos, len(episodes))
    random.setstate(state)
    options = descriptions[0][instruction_type]
    descriptions[0][instruction_type] = [options[key % len(options)]]
    if task in ARM_TAG_TASKS:
        env.arm_tag = ArmTag(infos[0]["{a}"])
    return descriptions


def save_frames(path):
    """Render the three cameras again from each step's saved poses."""
    images = {"head": [], "left": [], "right": []}
    for step in model.steps:
        env.scene.unpack_poses(step["poses"])
        env._update_render()
        env.cameras.update_picture()
        rgb = env.cameras.get_rgb()
        for name, frames in images.items():
            frames.append(rgb[f"{name}_camera"]["rgb"])
    np.savez_compressed(path, state=np.stack([s["state"] for s in model.steps] + [model.final_state]),
                        prompt=np.array([s["prompt"] for s in model.steps]), **{k: np.stack(v) for k, v in images.items()})


def save_episode(self, metrics):
    add_episode(self, metrics)
    one = AggregatedMetrics()
    add_episode(one, metrics)
    result = one.get_all_episodes()[0] | {"task": cli.task, "instruction": env.get_instruction()}
    if model.orchestrator and model.orchestrator.log_path:
        os.replace(model.orchestrator.log_path, model.orchestrator.log_path.with_name(f"{cli.task}_{metrics.seed}.jsonl"))
    if cli.collect and result["success"]:
        save_frames(frames_dir / f"{metrics.seed}.npz")
    (results_dir / f"{metrics.seed}.json").write_text(json.dumps(result, indent=1))


envs.utils.create_box = create_box  # before class_decorator imports the task, which copies the name
official.generate_episode_descriptions = fixed_instruction
AggregatedMetrics.add_episode = save_episode

try:
    Sapien_TEST()
except SystemExit:   # it exits with status 0
    sys.exit("SAPIEN cannot render on this GPU")
env = official.class_decorator(cli.task)
args["policy_name"] = policy.__name__
model = policy.Model(cli.server, VoloSubgoal if cli.orchestrator else None, record=cli.collect)
official.eval_policy(cli.task, env, args, model, st_seed=None, test_num=len(todo), instruction_type=instruction_type,
                     manifest=EpisodeManifest(entries=todo))
