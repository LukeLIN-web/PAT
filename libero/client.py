"""What every LIBERO episode shares: the environment, the observations and the requests to the agent."""
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from libero_max.env_factory import create_libero_env_with_retry
from openpi_client import image_tools
from robosuite.utils import camera_utils
from session import Session

MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
WAIT_STEPS = 10          # the objects settle before the first request
WAIT_ACTION = [0, 0, 0, 0, 0, 0, -1]
ACTIONS_PER_REQUEST = 5
CAMERA = "agentview"


def make_env(task, seed):
    def create():
        env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
                                 camera_heights=256, camera_widths=256)
        env.seed(0)
        return env, task.language

    def reseed(value):
        random.seed(value)
        np.random.seed(value)

    return create_libero_env_with_retry(create, policy_seed=seed, reseed=reseed)[0]


def axis_angle(quat):
    quat = np.asarray(quat, dtype=np.float64).copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    denominator = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(denominator, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / denominator


def images(observation):
    """The two camera images, turned by 180 degrees as in LIBERO's training set."""
    return [np.ascontiguousarray(observation[name][::-1, ::-1]) for name in ("agentview_image", "robot0_eye_in_hand_image")]


def robot_state(observation):
    return np.concatenate((observation["robot0_eef_pos"], axis_angle(observation["robot0_eef_quat"]), observation["robot0_gripper_qpos"]))


def pi05_request(observation, instruction, policy_seed, index):
    """pi0.5's inputs for the index-th request of an episode; the seed fixes its flow noise."""
    image, wrist = (image_tools.convert_to_uint8(image_tools.resize_with_pad(i, 224, 224)) for i in images(observation))
    seed = hashlib.sha256(b"%d:%d" % (policy_seed, index)).digest()[:4]
    return {"observation/image": image, "observation/wrist_image": wrist, "observation/state": robot_state(observation),
            "prompt": instruction, "libero_max_noise_seed": int.from_bytes(seed, "big")}


def orchestrator_inputs(sim, observation):
    """The full-size images for the orchestrator, and the pose, depth and camera for its tools."""
    image, wrist = images(observation)
    rgb, quat = observation[CAMERA + "_image"], np.asarray(observation["robot0_eef_quat"], dtype=np.float64)
    height, width = rgb.shape[:2]
    _, depth = sim.render(camera_name=CAMERA, width=width, height=height, depth=True)
    opening = min(float(np.mean(np.abs(observation["robot0_gripper_qpos"]))) / 0.04, 1.0)
    return {
        "observation/image_raw": image,
        "observation/wrist_image_raw": wrist,
        "observation/ee_pos": np.asarray(observation["robot0_eef_pos"], dtype=np.float64),
        "observation/ee_quat": np.array([quat[3], quat[0], quat[1], quat[2]]),
        "observation/gripper_position": np.array([1.0 - opening]),
        "observation/image_for_grasp": np.ascontiguousarray(rgb[::-1]),
        "observation/depth_for_grasp": camera_utils.get_real_depth_map(sim, np.ascontiguousarray(depth[::-1])).astype(np.float32),
        "observation/camera_K": camera_utils.get_camera_intrinsic_matrix(sim, CAMERA, height, width).flatten(),
        "observation/camera_extrinsic": camera_utils.get_camera_extrinsic_matrix(sim, CAMERA).flatten(),
    }


class Agent:
    """The agent of one episode: PAT's proxy on `port`, or pi0.5 itself with `alone`."""

    def __init__(self, port, alone, episode_id, policy_seed):
        self.alone, self.episode_id, self.policy_seed = alone, episode_id, policy_seed
        self.requests = 0
        self.tool_replies = 0
        self.log_dirs = set()
        self.session = Session(port)

    def act(self, sim, observation, instruction, step):
        """The next actions, and the instruction pi0.5 was given for them."""
        request = pi05_request(observation, instruction, self.policy_seed, self.requests)
        if not self.alone:
            request.update(orchestrator_inputs(sim, observation))
            request.update({"__episode_id": self.episode_id, "__task_slug": self.episode_id.replace("/", "__"), "__step": step})
        self.requests += 1
        reply = self.session.infer(request)
        actions = np.asarray(reply["actions"], dtype=np.float32)
        if actions.ndim != 2 or len(actions) < ACTIONS_PER_REQUEST or actions.shape[1] != 7:
            raise ValueError(f"invalid actions of shape {actions.shape}")
        self.tool_replies += "policy_timing" not in reply   # only pi0.5's own replies carry it
        if reply.get("orchestrator_episode_log_dir"):
            self.log_dirs.add(reply["orchestrator_episode_log_dir"])
        return actions[:ACTIONS_PER_REQUEST], reply.get("orchestrator_instruction") or instruction

    def close(self):
        self.session.close()

    def check_calls(self):
        """An episode in which a model call failed does not count: exit, and the next run repeats it."""
        for log_dir in self.log_dirs:
            log = Path(log_dir) / "vlm_calls.jsonl"
            text = log.read_text(encoding="utf-8") if log.exists() else ""
            complete = text[:text.rfind("\n") + 1]   # the proxy may still be writing the last line
            errors = [call["error"] for call in map(json.loads, complete.splitlines()) if call.get("error")]
            if errors:
                sys.exit(f"{len(errors)} model calls failed, the first with: {errors[0]}")
