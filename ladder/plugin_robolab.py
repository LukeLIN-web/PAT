"""PAT as a LADDER agent on RoboLab-Long; ladder/eval_robolab_long.sh starts it.

Each episode takes one free orchestrator port, sends it LADDER's observation in openpi's format every 8 control steps
and executes the returned joint positions.

Environment: PAT_PROXY_PORTS=<first>-<last>, PAT_LOCK_DIR, PAT_SITE (site-packages with websockets and openpi_client).
"""
import fcntl
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.append(os.environ["PAT_SITE"])   # last: LADDER's own packages come first
import websockets  # noqa: E402
from msgpack import _cmsgpack  # noqa: E402
from openpi_client import msgpack_numpy, websocket_client_policy  # noqa: E402

from ladder.components.inference.api.core.action import JointAnglesAction, ManipulatorAction  # noqa: E402

CHUNK = 8
REPLY_TIMEOUT_S = 600

# loaded by path: LADDER ships its own copy of the vlm_orchestrator package
_spec = importlib.util.spec_from_file_location(
    "volo_ik", Path(__file__).resolve().parents[1] / "third_party" / "VoLoAgent" / "vlm_orchestrator" / "grasp" / "ik.py")
volo_ik = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(volo_ik)


def lease_port():
    """A port no other episode holds, and its lock file; closing the file frees the port."""
    first, last = map(int, os.environ["PAT_PROXY_PORTS"].split("-"))
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        for port in range(first, last + 1):
            lock = open(os.path.join(os.environ["PAT_LOCK_DIR"], str(port)), "w")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return port, lock
            except BlockingIOError:
                lock.close()
        time.sleep(5)
    raise TimeoutError("no free orchestrator port")


def connect(port: int):
    for attempt in range(10):
        try:
            return websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=port)
        except websockets.exceptions.ConnectionClosed:
            if attempt == 9:
                raise
            time.sleep(10)


def quat_wxyz(r: np.ndarray) -> np.ndarray:
    t = np.trace(r)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k])
        q = [0.0] * 4
        q[0] = (r[k, j] - r[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (r[j, i] + r[i, j]) / s
        q[1 + k] = (r[k, i] + r[i, k]) / s
    return np.asarray(q)


def scene_inputs(obs: dict) -> dict:
    """The scene camera's image, its depth and intrinsics at the image's size (no reading = 0), and its pose in the robot base frame."""
    image = obs["images"]["scene"]
    cam = obs["depth"]["scene"]
    depth = np.nan_to_num(np.asarray(cam["depth_m"], dtype=np.float32), nan=0.0)
    h, w = image.shape[:2]
    sy, sx = depth.shape[0] / h, depth.shape[1] / w
    rows = np.minimum((np.arange(h) * sy).astype(int), depth.shape[0] - 1)
    cols = np.minimum((np.arange(w) * sx).astype(int), depth.shape[1] - 1)
    k = np.asarray(cam["intrinsics"], dtype=np.float64).copy()
    k[0] /= sx
    k[1] /= sy
    return {
        "observation/exterior_image_1_left_raw": image,
        "observation/depth_external": depth[np.ix_(rows, cols)],
        "observation/camera_K": k.reshape(9),
        "observation/camera_extrinsic": np.asarray(cam["base_from_camera"], dtype=np.float64).reshape(16),
    }


class PAT:
    def run(self, arm) -> None:
        port, lock = lease_port()
        slug = str((arm._episode.observation.metadata or {}).get("env_name", "ladder"))
        episode_id = f"{slug}-env{arm._episode.env_idx}"
        client = None
        # LADDER patches msgpack's Packer and unpackb with another array encoding; the C extension keeps the originals. One packer per thread.
        packer = _cmsgpack.Packer(default=msgpack_numpy.pack_array)
        try:
            client = connect(port)
            while True:
                obs = arm.observation
                joints = np.asarray(obs["joints"], dtype=np.float64)[:7]
                ee = volo_ik.forward_kinematics_robolab(joints)
                client._ws.send(packer.pack({
                    "observation/exterior_image_1_left": obs["images"]["main"],
                    "observation/wrist_image_left": obs["images"]["wrist"],
                    "observation/wrist_image_left_raw": obs["images"]["wrist"],
                    "observation/joint_position": joints,
                    "observation/gripper_position": np.array([1.0 - obs["gripper"]]),
                    "observation/ee_pos": ee[:3, 3],
                    "observation/ee_quat": quat_wxyz(ee[:3, :3]),
                    "prompt": arm.task,
                    "__episode_id": episode_id,
                    "__step": obs["step"],
                    "__task_slug": slug,
                } | scene_inputs(obs)))
                raw = client._ws.recv(timeout=REPLY_TIMEOUT_S)
                if isinstance(raw, str):
                    raise RuntimeError(f"orchestrator error:\n{raw}")
                reply = _cmsgpack.unpackb(raw, object_hook=msgpack_numpy.unpack_array)
                if reply.get("__episode_done"):
                    return
                for row in np.asarray(reply["actions"])[:CHUNK]:
                    closed = float(row[-1] > 0.5)
                    arm._episode.act(ManipulatorAction(
                        arm_action=JointAnglesAction(angles=np.asarray(row[:7], dtype=np.float32)),
                        gripper_action=1.0 - closed))
        finally:
            if client is not None:
                client._ws.close()
            lock.close()
