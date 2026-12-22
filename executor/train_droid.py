"""Fine-tune pi0.5-DROID (joint position) on kept episodes, with half of every batch from DROID.

  PY=envs/openpi/.venv/bin/python                     # after scripts/setup_droid.sh
  export HF_LEROBOT_HOME=<dataset dir> OPENPI_DATA_HOME=envs/openpi_cache
  $PY executor/train_droid.py to-lerobot --manifest <kept_episodes.py's manifest.jsonl> --frames <RECORD_FRAMES> --repo-id pat/robolab
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 $PY executor/train_droid.py train --repo-id pat/robolab --exp-name robolab \\
      --root <output dir> --droid-dir <dir holding droid/1.0.1> [--fsdp-devices N]

--repo-id a,b,... trains on several datasets as one. --fsdp-devices N shards the model over N GPUs; one GPU needs over 70 GB.
Serve <root>/checkpoints/pi05_droid_jointpos_bootstrap/<exp name>/19999 with openpi's pi05_droid_jointpos config.
"""

import argparse
import dataclasses
import functools
import json
import logging
import pathlib
import shutil
import sys
from unittest import mock

import numpy as np
import openpi
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms
from droid_mix import create_data_loader
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

sys.path.insert(0, str(pathlib.Path(openpi.__file__).resolve().parents[2] / "scripts"))
import train as openpi_train  # noqa: E402

SERVED = "pi05_droid_jointpos"
START = "gs://openpi-assets-simeval/pi05_droid_jointpos"
FEATURES = {
    **{k: {"dtype": "image", "shape": (224, 224, 3), "names": ["height", "width", "channel"]}
       for k in ("exterior_image_1_left", "wrist_image_left")},
    "joint_position": {"dtype": "float32", "shape": (7,), "names": ["joint_position"]},
    "gripper_position": {"dtype": "float32", "shape": (1,), "names": ["gripper_position"]},
    "actions": {"dtype": "float32", "shape": (8,), "names": ["actions"]},
}
OBSERVATIONS = [k for k in FEATURES if k != "actions"]


@dataclasses.dataclass(frozen=True)
class PadActions(_transforms.DataTransformFn):
    """Zero-pads the actions to the model's width before normalization, as the starting checkpoint was trained."""
    dim: int

    def __call__(self, data):
        return {**data, "actions": _transforms.pad_to_dim(np.asarray(data["actions"]), self.dim)}


@dataclasses.dataclass(frozen=True)
class KeptEpisodesConfig(_config.DataConfigFactory):
    """The served config's data transforms, with the joint actions turned into offsets from the current position."""

    def create(self, assets_dirs, model_config):
        served = _config.get_config(SERVED).data.data_transforms(model_config)
        to_absolute = served.outputs[0]
        repack = {f"observation/{k}": k for k in OBSERVATIONS} | {"actions": "actions", "prompt": "prompt"}
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=_transforms.Group(inputs=[_transforms.RepackTransform(repack)]),
            data_transforms=served.push(inputs=[_transforms.DeltaActions(to_absolute.mask), PadActions(model_config.action_dim)]),
            model_transforms=_config.ModelTransformFactory()(model_config),
        )


def make_config(repo_id, root):
    served = _config.get_config(SERVED)
    return _config.TrainConfig(
        name="pi05_droid_jointpos_bootstrap", model=served.model,
        data=KeptEpisodesConfig(
            repo_id=repo_id, base_config=_config.DataConfig(prompt_from_task=True),
            assets=_config.AssetsConfig(assets_dir=f"{START}/assets", asset_id=served.data.assets.asset_id)),
        weight_loader=weight_loaders.CheckpointWeightLoader(f"{START}/params"),
        batch_size=32, num_train_steps=20_000, save_interval=5_000, keep_period=5_000, wandb_enabled=False,
        checkpoint_base_dir=str(root / "checkpoints"), assets_base_dir=str(root / "assets"),
    )


def consecutive(t):
    """Row indices split into maximal runs of consecutive steps."""
    return np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) != 1) + 1)


def to_lerobot(manifest, frames_dir, repo_id, overwrite):
    """One LeRobot episode per run of consecutive steps pi0.5 acted on, each frame with its own subgoal."""
    out = HF_LEROBOT_HOME / repo_id
    if overwrite and out.exists():
        shutil.rmtree(out)
    ds = LeRobotDataset.create(repo_id=repo_id, robot_type="droid_franka_robotiq", fps=15, features=FEATURES, image_writer_threads=16)
    used = 0
    for row in map(json.loads, manifest.read_text().splitlines()):
        src = frames_dir / row["key"]
        if not json.loads((src / "gate.json").read_text())["ok"]:
            continue
        with np.load(src / "frames.npz") as f:
            keep = f["source"] == "pi05"
            d = {k: f[k][keep] for k in (*OBSERVATIONS, "action", "t")}
        subgoal = {t: s for t0, t1, s in row["segments"] for t in range(t0, t1)}
        for run in consecutive(d["t"]):
            for i in run:
                ds.add_frame({**{k: d[k][i] for k in OBSERVATIONS}, "actions": d["action"][i], "task": subgoal[int(d["t"][i])]})
            ds.save_episode()
        used += 1
    print(f"{used} kept episodes, {ds.meta.total_frames} frames in {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    convert = sub.add_parser("to-lerobot")
    convert.add_argument("--manifest", required=True, type=pathlib.Path)
    convert.add_argument("--frames", required=True, type=pathlib.Path, help="RECORD_FRAMES of the collection")
    convert.add_argument("--repo-id", required=True, help="the dataset is written to $HF_LEROBOT_HOME/<repo id>")
    convert.add_argument("--overwrite", action="store_true")
    train = sub.add_parser("train")
    train.add_argument("--repo-id", required=True)
    train.add_argument("--exp-name", required=True)
    train.add_argument("--root", required=True, type=pathlib.Path, help="checkpoints go to <root>/checkpoints")
    train.add_argument("--droid-dir", required=True, help="holds droid/1.0.1")
    train.add_argument("--fsdp-devices", type=int, default=1)
    train.add_argument("--num-train-steps", type=int, default=20_000)
    train.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.cmd == "to-lerobot":
        to_lerobot(args.manifest, args.frames, args.repo_id, args.overwrite)
        return
    sys.stdout.reconfigure(line_buffering=True)
    logging.basicConfig(level=logging.INFO, force=True)
    config = dataclasses.replace(make_config(args.repo_id, args.root.resolve()), exp_name=args.exp_name, overwrite=args.overwrite,
                                 fsdp_devices=args.fsdp_devices, num_train_steps=args.num_train_steps)
    with mock.patch.object(_data_loader, "create_data_loader", functools.partial(create_data_loader, droid_dir=args.droid_dir)):
        openpi_train.main(config)


if __name__ == "__main__":
    main()
