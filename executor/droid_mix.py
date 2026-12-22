"""Training batches of executor/train_droid.py: half kept-episode frames, half DROID 1.0.1 frames.

The DROID half is the data of openpi's pi05_full_droid_finetune (successful episodes, idle filter, a random exterior camera
and instruction per episode), drawn as a function of the config's seed. Its shuffle buffer holds encoded images, decoded
after the draw. Both halves go through the kept episodes' transforms and norm stats.
"""

import dataclasses
import functools
import itertools
import json
import pathlib
from unittest import mock

import dlimp as dl
import jax
import numpy as np
import openpi.shared.download as download
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import tensorflow as tf
import tensorflow_datasets as tfds
import torch

SHUFFLE_BUFFER = 250_000   # frames
INTERLEAVE = 8             # files read at once, and episodes interleaved into the frame stream


class MixedBatches:
    """Numpy batches: the kept episodes' samples, then DROID's."""

    def __init__(self, kept, droid):
        self._kept, self._droid = kept, droid

    def __iter__(self):
        kept = itertools.chain.from_iterable(itertools.repeat(self._kept))   # a new epoch when one runs out
        for k, d in zip(kept, self._droid):
            yield jax.tree.map(lambda x, y: np.concatenate([x, y]), k, d)


class WritableBatches:
    """A tf.data dataset's batches as writable numpy copies: DeltaActions subtracts in place."""

    def __init__(self, dataset):
        self._dataset = dataset

    def __iter__(self):
        for b in self._dataset.as_numpy_iterator():
            yield jax.tree.map(np.array, b)


def idle_filter_table(path):
    """The (episode, step) keys openpi's idle filter keeps."""
    ranges = json.loads(pathlib.Path(download.maybe_download(path)).read_text())
    keys = [f"{episode}--{t}" for episode, spans in ranges.items() for start, end in spans for t in range(start, end)]
    return tf.lookup.StaticHashTable(tf.lookup.KeyValueTensorInitializer(keys, [True] * len(keys)), default_value=False)


def droid_stream(droid_dir, filter_path, action_horizon, batch_size, *, seed, shuffle):
    """Batches of openpi's DroidRldsDataset over <droid_dir>/droid/1.0.1."""
    tf.config.set_visible_devices([], "GPU")
    table = idle_filter_table(filter_path)

    def restructure(i, traj):
        keys = tf.random.experimental.stateless_split(tf.stack([tf.constant(seed, tf.int64), i]), 2)
        obs, meta = traj["observation"], traj["traj_metadata"]["episode_metadata"]
        step_id = meta["recording_folderpath"] + "--" + meta["file_path"] + "--" + tf.as_string(tf.range(tf.shape(traj["action"])[0]))
        return {
            "actions": tf.concat((traj["action_dict"]["joint_position"], traj["action_dict"]["gripper_position"]), axis=-1),
            "observation": {
                "image": tf.cond(tf.random.stateless_uniform([], seed=keys[0]) > 0.5,
                                 lambda: obs["exterior_image_1_left"], lambda: obs["exterior_image_2_left"]),
                "wrist_image": obs["wrist_image_left"],
                "joint_position": obs["joint_position"],
                "gripper_position": obs["gripper_position"],
            },
            "prompt": tf.stack([traj["language_instruction"], traj["language_instruction_2"], traj["language_instruction_3"]]
                               )[tf.random.stateless_uniform([], seed=keys[1], maxval=3, dtype=tf.int32)],
            "passes_filter": table.lookup(step_id),
        }

    def chunk_actions(traj):
        """Each step's next action_horizon actions, the last one repeated past the end."""
        n = tf.shape(traj["actions"])[0]
        return {**traj, "actions": tf.gather(traj["actions"], tf.minimum(tf.range(n)[:, None] + tf.range(action_horizon)[None], n - 1))}

    def succeeded(traj):
        return tf.strings.regex_full_match(traj["traj_metadata"]["episode_metadata"]["file_path"][0], ".*success.*")

    def passes_filter(frame):
        return frame["passes_filter"]

    def without_flag(frame):
        return {k: v for k, v in frame.items() if k != "passes_filter"}

    def decode(frame):
        obs = frame["observation"]
        return {**frame, "observation": {**obs, **{k: tf.io.decode_image(obs[k], expand_animations=False, dtype=tf.uint8)
                                                    for k in ("image", "wrist_image")}}}

    with mock.patch.object(tfds, "ReadConfig", functools.partial(tfds.ReadConfig, shuffle_seed=seed)):
        dataset = dl.DLataset.from_rlds(tfds.builder("droid", data_dir=droid_dir, version="1.0.1"),
                                        split="train", shuffle=shuffle, num_parallel_reads=INTERLEAVE)
    dataset = (dataset.filter(succeeded).repeat().enumerate().traj_map(restructure).traj_map(chunk_actions)
               .flatten(num_parallel_calls=INTERLEAVE).filter(passes_filter).map(without_flag)
               .shuffle(SHUFFLE_BUFFER, seed=seed)
               .frame_map(decode)
               .batch(batch_size)
               .with_ram_budget(1))
    options = tf.data.Options()
    options.deterministic = True
    return dataset.with_options(options)


def create_data_loader(config, *, droid_dir, sharding, shuffle):
    """Stands in for openpi's create_data_loader in its train.py; config.data.repo_id may list several datasets, comma-separated."""
    half, horizon = config.batch_size // 2, config.model.action_horizon
    kept_data = config.data.create(config.assets_dirs, config.model)
    rlds = dataclasses.replace(_config.get_config("pi05_full_droid_finetune").data, rlds_data_dir=droid_dir,
                               assets=config.data.assets).create(config.assets_dirs, config.model)
    droid_data = dataclasses.replace(kept_data, repack_transforms=rlds.repack_transforms)
    frames = torch.utils.data.ConcatDataset(
        [_data_loader.create_torch_dataset(dataclasses.replace(kept_data, repo_id=r), horizon, config.model)
         for r in kept_data.repo_id.split(",")])
    kept = _data_loader.TorchDataLoader(_data_loader.transform_dataset(frames, kept_data), local_batch_size=half,
                                        shuffle=shuffle, num_workers=config.num_workers, seed=config.seed).torch_loader
    droid = droid_stream(droid_dir, rlds.filter_dict_path, horizon, half, seed=config.seed, shuffle=shuffle)
    droid = _data_loader.transform_iterable_dataset(WritableBatches(droid), droid_data, is_batched=True)
    return _data_loader.DataLoaderImpl(kept_data, _data_loader.RLDSDataLoader(MixedBatches(kept, droid), sharding=sharding))
