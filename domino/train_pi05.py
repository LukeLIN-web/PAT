"""The bootstrapping round of DOMINO's pi0.5: convert the kept episodes and DOMINO's own training data, then fine-tune on both.

  PY=envs/DOMINO/policy/pi05/.venv/bin/python
  $PY domino/train_pi05.py kept <OUT of COLLECT=1 domino/eval.sh> --out data/domino/kept
  $PY domino/train_pi05.py original data/domino/dataset --out data/domino/original
  $PY domino/train_pi05.py train --kept data/domino/kept --original data/domino/original --start checkpoints/domino_base --out checkpoints/domino_bootstrap

The kept episodes are the successful ones; every frame is labelled with the sentence pi0.5 received at that step. Training keeps
DOMINO's LoRA config and normalization, draws half of each batch from either set, and writes <out>/<steps>/. It uses every GPU in
CUDA_VISIBLE_DEVICES.
"""
import argparse
import concurrent.futures
import dataclasses
import functools
import json
import logging
import multiprocessing
import os
import pathlib
import sys
import tempfile
import zlib
from unittest import mock

import cv2
import jax
import numpy as np
import openpi
import openpi.training.config as openpi_config
import openpi.training.data_loader as data_loader
import openpi.training.weight_loaders as weight_loaders
import torch

OPENPI = pathlib.Path(openpi.__file__).resolve().parents[2]
sys.path += [str(OPENPI / "scripts"), str(OPENPI / "examples" / "aloha_real")]
import convert_aloha_data_to_lerobot_robotwin as aloha  # noqa: E402
import process_data  # noqa: E402
import train as openpi_train  # noqa: E402

CONFIG = "pi05_aloha_lora_base"
SETTING = "aloha-agilex_clean_level1"
EPISODES = 50  # per task of DOMINO's training data
CAMERAS = {"cam_high": "head", "cam_left_wrist": "left", "cam_right_wrist": "right"}


def new_dataset(path):
    """An empty LeRobot dataset in DOMINO's format. An absolute path as the repo id puts it there."""
    return aloha.create_empty_dataset(str(path), robot_type="aloha", mode="image",
                                      dataset_config=aloha.DatasetConfig(image_writer_processes=0, image_writer_threads=4))


def jpeg(image):
    return cv2.imdecode(cv2.imencode(".jpg", image)[1], cv2.IMREAD_COLOR)


def convert_kept(args, job):
    """Same image path as DOMINO's data (JPEG, resize, JPEG); the action is the next joint state."""
    results = sorted(args.source.glob("episodes/*/*.json"), key=lambda p: (p.parent.name, int(p.stem)))
    kept = [p for p in results if json.loads(p.read_text())["success"]][job::args.jobs]
    if not kept:
        return
    dataset = new_dataset(args.out / str(job))
    for result in kept:
        episode = dict(np.load(args.source / "frames" / result.parent.name / f"{result.stem}.npz"))
        state = episode["state"].astype(np.float32)
        for t, prompt in enumerate(episode["prompt"].tolist()):
            images = {f"observation.images.{camera}": jpeg(cv2.resize(jpeg(episode[name][t]), (640, 480)))
                      for camera, name in CAMERAS.items()}
            dataset.add_frame({"observation.state": state[t], "action": state[t + 1], "task": prompt, **images})
        dataset.save_episode()
    dataset.stop_image_writer()


def convert_original(args, job):
    """DOMINO's own conversion scripts; the instruction of each episode is drawn with a fixed seed."""
    tasks = sorted(p.parent.name for p in args.source.glob(f"*/{SETTING}"))[job::args.jobs]
    if not tasks:
        return
    dataset = new_dataset(args.out / str(job))
    for task in tasks:
        with tempfile.TemporaryDirectory(dir=args.out) as scratch:
            process_data.data_transform(str(args.source / task / SETTING), EPISODES, scratch)
            for i in range(EPISODES):
                np.random.seed(zlib.crc32(f"{task}/{i}".encode()))
                aloha.populate_dataset(dataset, [pathlib.Path(scratch, f"episode_{i}", f"episode_{i}.hdf5")], task=task)
    dataset.stop_image_writer()


def convert(args):
    args.source, args.out = args.source.resolve(), args.out.resolve()
    args.out.mkdir(parents=True)
    with concurrent.futures.ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        list(pool.map(functools.partial(args.convert, args), range(args.jobs)))
    infos = [json.loads(p.read_text()) for p in sorted(args.out.glob("*/meta/info.json"))]
    print(f"{args.out}: {sum(i['total_episodes'] for i in infos)} episodes, {sum(i['total_frames'] for i in infos)} frames")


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


def mixed_data_loader(sources, config, *, sharding, shuffle, num_workers):
    """Replaces openpi's create_data_loader: an equal share of every batch from each of the sources."""
    data = config.data.create(config.assets_dirs, config.model)
    loaders = []
    for source in sources:
        dataset = torch.utils.data.ConcatDataset([
            data_loader.create_torch_dataset(dataclasses.replace(data, repo_id=str(info.parents[1])), config.model.action_horizon, config.model)
            for info in sorted(source.resolve().glob("*/meta/info.json"))])
        logging.info(f"{source}: {len(dataset)} frames")
        loaders.append(data_loader.TorchDataLoader(
            data_loader.transform_dataset(dataset, data), local_batch_size=config.batch_size // len(sources), shuffle=shuffle,
            num_workers=num_workers, seed=config.seed).torch_loader)
    return data_loader.DataLoaderImpl(data, data_loader.RLDSDataLoader(MixedBatches(loaders), sharding=sharding))


def train(args):
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")
    base = openpi_config.get_config(CONFIG)
    start, out = args.start.resolve(), args.out.resolve()
    asset_id, = (p.name for p in (start / "assets").iterdir())
    config = dataclasses.replace(
        base, checkpoint_base_dir=str(out.parent.parent), name=out.parent.name, exp_name=out.name,  # openpi joins the three
        data=dataclasses.replace(base.data, assets=openpi_config.AssetsConfig(assets_dir=str(start / "assets"), asset_id=asset_id)),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(start / "params")),
        lr_schedule=dataclasses.replace(base.lr_schedule, warmup_steps=args.steps // 20, decay_steps=args.steps),
        ema_decay=None, batch_size=32, num_train_steps=args.steps, save_interval=args.steps, wandb_enabled=False)
    with mock.patch.object(data_loader, "create_data_loader", functools.partial(mixed_data_loader, [args.kept, args.original])):
        openpi_train.main(config)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = ap.add_subparsers(required=True)
    for name, function, jobs in (("kept", convert_kept, 8), ("original", convert_original, 7)):
        sub = commands.add_parser(name)
        sub.add_argument("source", type=pathlib.Path)
        sub.add_argument("--out", required=True, type=pathlib.Path)
        sub.add_argument("--jobs", type=int, default=jobs, help="parallel processes, one dataset each")
        sub.set_defaults(run=convert, convert=function)
    sub = commands.add_parser("train")
    for name in ("--kept", "--original", "--start", "--out"):
        sub.add_argument(name, required=True, type=pathlib.Path)
    sub.add_argument("--steps", type=int, default=20_000)
    sub.set_defaults(run=train)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    args.run(args)


if __name__ == "__main__":
    main()
