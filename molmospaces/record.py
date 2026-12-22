"""PAT on MolmoSpaces, also saving pi0.5's input and the executed action of every step; molmospaces/eval.sh RECORD_FRAMES=<dir>.

Writes $RECORD_FRAMES/<task>/house<H>/<episode id>/: frames.npz, a row per step, then gate.json.
"""
import json
import os
from pathlib import Path

import numpy as np
from client import PatEvalConfig, PatPolicy, PatPolicyConfig
from molmo_spaces.data_generation.pipeline import ParallelRolloutRunner
from molmo_spaces.evaluation.json_eval_runner import JsonEvalRunner
from molmo_spaces.policy.base_policy import PolicyFactory
from molmo_spaces.policy.learned_policy.pi_policy import PI_Policy
from molmo_spaces.tasks.task import BaseMujocoTask
from molmo_spaces.utils.function_utils import make_lenient

FRAMES = {"exterior_image_1_left": (np.uint8, (224, 224, 3)), "wrist_image_left": (np.uint8, (224, 224, 3)),
          "joint_position": (np.float32, (7,)), "gripper_position": (np.float32, (1,)), "t": (np.int32, ()),
          "action": (np.float32, (8,)), "source": ("<U4", ()), "prompt": (str, ())}
INPUTS = ("exterior_image_1_left", "wrist_image_left", "joint_position", "gripper_position")
SENSORS = ("exo_camera_1", "wrist_camera", "qpos")   # what PI_Policy.obs_to_model_input reads


class RecordingPolicy(PatPolicy):
    def reset(self) -> None:
        super().reset()
        self.frames = {k: [] for k in FRAMES}
        self.log_dir = None

    def get_action_chunk(self, observation) -> list[dict[str, np.ndarray] | None]:
        actions = super().get_action_chunk(observation)
        self.log_dir = self.reply.get("orchestrator_episode_log_dir", self.log_dir)
        self.fed = self.request   # the input of the chunk's first step
        return actions

    def record_step(self, action: dict) -> None:
        """Called before the task executes the action."""
        fed, self.fed = self.fed, None
        if fed is None:   # inside a chunk the task reads no sensors
            fed = PI_Policy.obs_to_model_input(self, {k: self.task.sensor_suite.sensors[k].get_observation(self.task.env, self.task) for k in SENSORS})
        row = {k: fed[f"observation/{k}"] for k in INPUTS} | dict(
            t=self.task.num_steps_taken(), action=np.r_[action["arm"], action["gripper"] / 255.0],
            source="pi05" if "policy_timing" in self.reply else "tool",
            prompt=self.reply.get("orchestrator_instruction") or self.request["prompt"])
        for k, v in row.items():
            self.frames[k].append(v)

    def save_frames(self) -> None:
        d = Path(os.environ["RECORD_FRAMES"], os.environ["TASK_NAME"], f"house{self.house}", self.episode_id)
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "frames.npz", **{k: np.asarray(v, FRAMES[k][0]).reshape(-1, *FRAMES[k][1]) for k, v in self.frames.items()})
        success = bool(np.any([s[0] for s in self.task.success_cache]))
        n, steps = len(self.frames["t"]), self.task.num_steps_taken()
        (d / "gate.json").write_text(json.dumps(dict(ok=success and n == steps, success=success, steps=steps, recorded_steps=n,
                                                     orchestrator_log_dir=self.log_dir)))


_apply_action = BaseMujocoTask._apply_action


def _record_then_apply_action(self, action) -> None:
    self._registered_policy.record_step(action if isinstance(action, dict) else action[0])
    _apply_action(self, action)


def _run_single_rollout(episode_seed, task, policy, **kwargs) -> bool:
    success = ParallelRolloutRunner.run_single_rollout(episode_seed, task, policy, **kwargs)
    policy.save_frames()
    return success


BaseMujocoTask._apply_action = _record_then_apply_action
JsonEvalRunner.run_single_rollout = staticmethod(_run_single_rollout)


class RecordingPolicyConfig(PatPolicyConfig):
    policy_cls: type = RecordingPolicy
    policy_factory: PolicyFactory | None = make_lenient(RecordingPolicy)


class RecordEvalConfig(PatEvalConfig):
    policy_config: RecordingPolicyConfig = RecordingPolicyConfig()
