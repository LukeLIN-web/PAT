"""The bootstrapping round of pi0.5 on LIBERO: convert the kept episodes, then fine-tune on them and LIBERO's training set.

  PY=envs/openpi/.venv/bin/python
  $PY libero/train_pi05.py convert <OUT of libero/collect.sh> --out data/libero/kept
  $PY libero/train_pi05.py train data/libero/kept --out checkpoints/libero_bootstrap

Full fine-tuning from openpi's pi05_libero with its normalization; half of each batch comes from the kept episodes, half from
physical-intelligence/libero, which is downloaded to HF_LEROBOT_HOME. Training needs more than 70 GB on one GPU, or --fsdp-devices N
to split the model over N. It writes <out>/<step>/, to be served as PI05.
"""
import argparse
import dataclasses
import importlib.util
import logging
import os
import pathlib
import sys
from unittest import mock

import jax
import numpy as np
import openpi
import openpi.training.config as openpi_config
import openpi.training.data_loader as data_loader
import openpi.training.weight_loaders as weight_loaders
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

SERVED = openpi_config.get_config("pi05_libero")
START = "gs://openpi-assets/checkpoints/pi05_libero"
LIBERO = SERVED.data.repo_id
FEATURES = {
    "image": {"dtype": "image", "shape": (256, 256, 3), "names": ["height", "width", "channel"]},
    "wrist_image": {"dtype": "image", "shape": (256, 256, 3), "names": ["height", "width", "channel"]},
    "state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
    "actions": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
}


def load_openpi_train():
    spec = importlib.util.spec_from_file_location("openpi_train", pathlib.Path(openpi.__file__).resolve().parents[2] / "scripts/train.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module   # the data loader's worker processes look its classes up by name
    spec.loader.exec_module(module)
    return module


def convert(args):
    """One LeRobot dataset in the format of physical-intelligence/libero, each frame labelled with the subgoal pi0.5 was given."""
    dataset = LeRobotDataset.create(repo_id=str(args.out.resolve()), robot_type="panda", fps=10, features=FEATURES, image_writer_threads=16)
    for path in sorted(args.source.glob("episodes/*/frames.npz")):
        episode = dict(np.load(path))
        actions = episode["action"]
        actions[:, -1] = np.where(actions[:, -1] > 0, 1.0, -1.0)   # the gripper is open or closed in the training set
        for image, wrist, state, action, prompt in zip(episode["image"], episode["wrist_image"], episode["state"], actions, episode["prompt"].tolist()):
            dataset.add_frame({"image": image, "wrist_image": wrist, "state": state, "actions": action, "task": prompt})
        dataset.save_episode()
    dataset.stop_image_writer()
    print(f"{args.out}: {dataset.meta.total_episodes} episodes, {dataset.meta.total_frames} frames")


class MixedBatches:
    """Endless batches, each the concatenation of one batch from every loader."""

    def __init__(self, loaders):
        self.loaders = loaders

    def __iter__(self):
        def endless(loader):
            while True:
                yield from loader
        for batches in zip(*map(endless, self.loaders)):
            yield jax.tree.map(lambda *parts: np.concatenate(parts), *batches)


def mixed_data_loader(config, *, sharding=None, shuffle=False):
    """Replaces openpi's create_data_loader: half of every batch from the kept episodes, half from LIBERO."""
    kept = config.data.create(config.assets_dirs, config.model)
    loaders = []
    for repo_id in (kept.repo_id, LIBERO):
        data = dataclasses.replace(kept, repo_id=repo_id)
        dataset = data_loader.create_torch_dataset(data, config.model.action_horizon, config.model)
        logging.info(f"{repo_id}: {len(dataset)} frames")
        loaders.append(data_loader.TorchDataLoader(
            data_loader.transform_dataset(dataset, data), local_batch_size=config.batch_size // 2, shuffle=shuffle,
            num_workers=config.num_workers, seed=config.seed).torch_loader)
    return data_loader.DataLoaderImpl(kept, data_loader.RLDSDataLoader(MixedBatches(loaders), sharding=sharding))


def train(args):
    out = args.out.resolve()
    config = openpi_config.TrainConfig(
        checkpoint_base_dir=str(out.parent.parent), name=out.parent.name, exp_name=out.name,   # openpi joins the three
        model=SERVED.model,
        data=dataclasses.replace(SERVED.data, repo_id=str(args.kept.resolve()),
                                 assets=openpi_config.AssetsConfig(assets_dir=f"{START}/assets", asset_id=LIBERO)),
        weight_loader=weight_loaders.CheckpointWeightLoader(f"{START}/params"),
        batch_size=32, num_train_steps=args.steps, save_interval=5_000, keep_period=5_000, wandb_enabled=False,
        fsdp_devices=args.fsdp_devices)
    with mock.patch.object(data_loader, "create_data_loader", mixed_data_loader):
        load_openpi_train().main(config)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("convert")
    command.add_argument("source", type=pathlib.Path)
    command.add_argument("--out", required=True, type=pathlib.Path)
    command.set_defaults(run=convert)
    command = commands.add_parser("train")
    command.add_argument("kept", type=pathlib.Path)
    command.add_argument("--out", required=True, type=pathlib.Path)
    command.add_argument("--steps", type=int, default=20_000)
    command.add_argument("--fsdp-devices", type=int, default=1)
    command.set_defaults(run=train)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")
    args.run(args)


if __name__ == "__main__":
    main()
