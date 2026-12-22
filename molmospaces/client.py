"""MolmoSpaces policies of PAT and of pi0.5 alone, run by the official eval_main.py; molmospaces/eval.sh starts it.

  client:PatEvalConfig    every episode talks to an orchestrator proxy of its own
  client:Pi05EvalConfig   MolmoSpaces' own pi0.5 policy, connected to the pi0.5 server

Environment: PROXY_PORTS=<first>-<last>, LEASE_DIR (lock files of the proxies in use), VOLOAGENT and TASK_NAME for PAT;
PI05_PORT for pi0.5 alone.
"""
import fcntl
import importlib.util
import logging
import os
import time
import uuid

import numpy as np
import websockets
from molmo_spaces.configs.policy_configs_baselines import PiPolicyConfig
from molmo_spaces.evaluation.configs.evaluation_configs import PiPolicyEvalConfig
from molmo_spaces.molmo_spaces_constants import ASSETS_DIR
from molmo_spaces.policy.base_policy import PolicyFactory
from molmo_spaces.policy.learned_policy.pi_policy import PI_Policy
from molmo_spaces.utils import grasps
from molmo_spaces.utils.function_utils import make_lenient
from molmo_spaces.utils.pose import pose_mat_to_7d
from openpi_client import msgpack_numpy, websocket_client_policy

log = logging.getLogger(__name__)

LEASE_RETRY_S, LEASE_TIMEOUT_S = 5, 600
CONNECT_TRIES, CONNECT_RETRY_S = 10, 10
REPLY_TIMEOUT_S = 600

_library_joint_grasp_path = grasps.get_joint_grasp_path


def _joint_grasp_path(uid, joint_name, grasp_libraries=None):
    """The doors and drawers built into iTHOR scenes are in no object library; their grasps are found by path."""
    path = _library_joint_grasp_path(uid, joint_name, grasp_libraries)
    if path is None and uid and joint_name:
        direct = ASSETS_DIR / f"grasps/droid/{uid}/{joint_name}_grasps_filtered.npz"
        path = direct if direct.exists() else None
    return path


grasps.get_joint_grasp_path = _joint_grasp_path


def _load_ik():
    """VoLoAgent's ik.py alone: importing the package would need all of the orchestrator's dependencies."""
    spec = importlib.util.spec_from_file_location("volo_ik", os.path.join(os.environ["VOLOAGENT"], "vlm_orchestrator/grasp/ik.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ik = _load_ik()


def lease_proxy():
    """(port, lock file) of a proxy no other worker uses; closing the file returns it."""
    first, last = map(int, os.environ["PROXY_PORTS"].split("-"))
    deadline = time.monotonic() + LEASE_TIMEOUT_S
    while time.monotonic() < deadline:
        for port in range(first, last + 1):
            if os.path.exists(os.path.join(os.environ["LEASE_DIR"], f"{port}.stuck")):
                continue
            lock = open(os.path.join(os.environ["LEASE_DIR"], f"{port}.lock"), "w")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return port, lock
            except BlockingIOError:
                lock.close()
        time.sleep(LEASE_RETRY_S)
    raise TimeoutError(f"no free proxy in ports {first}-{last}")


class PatPolicy(PI_Policy):
    def __init__(self, exp_config) -> None:
        super().__init__(exp_config)
        self.model_name = os.path.basename(self.checkpoint_path)
        self.lease = None

    def reset(self) -> None:
        super().reset()
        self.episode_id = uuid.uuid4().hex
        self.house = int(self.task.config.task_sampler_config.house_inds[0])

    def obs_to_model_input(self, obs: list[dict]) -> dict:
        """pi0.5's inputs, plus the raw images, depth, camera and end-effector pose the orchestrator and its tools read."""
        request = super().obs_to_model_input(obs)
        camera = obs[0]["sensor_param_exo_camera_1"]
        arm = self.task.env.current_robot.robot_view.get_move_group("arm")
        base_from_camera = np.linalg.inv(arm.root_frame_to_world) @ np.asarray(camera["cam2world_gl"])   # x right, y down, z forward
        ee = pose_mat_to_7d(ik.forward_kinematics_robolab(request["observation/joint_position"]))
        return request | {
            "observation/exterior_image_1_left_raw": obs[0]["exo_camera_1"],
            "observation/wrist_image_left_raw": obs[0]["wrist_camera"],
            "observation/depth_external": obs[0]["exo_camera_1_depth"],
            "observation/camera_K": np.asarray(camera["intrinsic_cv"]).reshape(9),
            "observation/camera_extrinsic": base_from_camera.reshape(16),
            "observation/ee_pos": ee[:3],
            "observation/ee_quat": ee[3:],
            "__episode_id": self.episode_id,
            "__step": self.task.num_steps_taken(),
            "__task_slug": f"{os.environ['TASK_NAME']}_house{self.house}",
        }

    def connect(self) -> None:
        self.port, self.lease = lease_proxy()
        for attempt in range(1, CONNECT_TRIES + 1):
            try:
                self.model = websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=self.port)
                return
            except websockets.exceptions.ConnectionClosed:   # the proxy hangs up while pi0.5 compiles its first inference
                if attempt == CONNECT_TRIES:
                    self.close()
                    raise
                time.sleep(CONNECT_RETRY_S)

    def ask(self, request: dict) -> dict:
        """WebsocketClientPolicy.infer with a time limit. A lost reply ends the episode with an error: a new session would replan it."""
        try:
            self.model._ws.send(self.model._packer.pack(request))
            raw = self.model._ws.recv(timeout=REPLY_TIMEOUT_S)
            if isinstance(raw, str):
                raise RuntimeError(f"orchestrator proxy error:\n{raw}")
        except Exception as error:
            if isinstance(error, TimeoutError):   # still busy with this request: no other episode may use the proxy
                open(os.path.join(os.environ["LEASE_DIR"], f"{self.port}.stuck"), "w").close()
                log.error("no reply from the proxy on port %d within %d s", self.port, REPLY_TIMEOUT_S)
            self.close()
            raise
        return msgpack_numpy.unpackb(raw)

    def get_action_chunk(self, observation) -> list[dict[str, np.ndarray] | None]:
        self.request = self.obs_to_model_input(observation)
        if self.model is None:
            self.connect()
        self.reply = self.ask(self.request)
        if self.reply.get("__episode_done"):
            return [None]
        return [self.model_output_to_action(a) for a in np.asarray(self.reply["actions"])[: self.chunk_size]]

    def close(self) -> None:
        if self.model is not None:
            self.model._ws.close()
            self.model = None
        if self.lease is not None:
            self.lease.close()
            self.lease = None


class Pi05EvalConfig(PiPolicyEvalConfig):
    policy_config: PiPolicyConfig = PiPolicyConfig(remote_config=dict(host="127.0.0.1", port=int(os.environ["PI05_PORT"])))

    def model_post_init(self, __context) -> None:
        super().model_post_init(__context)
        self.task_sampler_config.episodes_per_batch = 10**6   # one work item per house; every further one would repeat all its episodes


class PatPolicyConfig(PiPolicyConfig):
    force_enable_depth: bool = True
    policy_cls: type = PatPolicy
    policy_factory: PolicyFactory | None = make_lenient(PatPolicy)


class PatEvalConfig(Pi05EvalConfig):
    policy_config: PatPolicyConfig = PatPolicyConfig()
