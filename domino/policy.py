"""The policy that DOMINO's evaluation loop calls: pi0.5 behind domino/serve_pi05.py, alone or under PAT's orchestrator."""
import numpy as np
from openpi_client import msgpack_numpy
from websockets.sync.client import connect

CHUNK = 50  # actions executed per pi0.5 inference


class Model:
    """new_orchestrator makes one orchestrator loop per episode (None: pi0.5 alone); record keeps what the training frames need."""

    def __init__(self, server, new_orchestrator, record):
        self.connection = connect(server, compression=None, max_size=None, ping_interval=None, open_timeout=None)
        self.connection.recv()  # the server's metadata
        self.packer = msgpack_numpy.Packer()
        self.new_orchestrator, self.record = new_orchestrator, record

    def infer(self, inputs):
        self.connection.send(self.packer.pack(inputs))
        reply = self.connection.recv()
        if isinstance(reply, str):
            raise RuntimeError(f"pi0.5 server error:\n{reply}")
        return msgpack_numpy.unpackb(reply)["actions"]


def joint_state(env):
    return np.array(env.robot.get_left_arm_jointState() + env.robot.get_right_arm_jointState())


def reset_model(model):
    model.orchestrator = model.new_orchestrator() if model.new_orchestrator else None
    model.steps, model.final_state = [], None


def eval(env, model, observation):
    """One pi0.5 inference and its action chunk."""
    head, left, right = (observation["observation"][f"{name}_camera"]["rgb"] for name in ("head", "left", "right"))
    prompt = env.get_instruction()
    if model.orchestrator:
        prompt = model.orchestrator.instruction({"instruction": prompt, "step": env.take_action_cnt, "images": {"main": head}})
    actions = model.infer({
        "state": observation["joint_action"]["vector"],
        "images": {"cam_high": head.transpose(2, 0, 1), "cam_left_wrist": left.transpose(2, 0, 1),
                   "cam_right_wrist": right.transpose(2, 0, 1)},
        "prompt": prompt,
    })
    for action in actions[:CHUNK]:
        count = env.take_action_cnt
        if model.record:
            step = {"state": joint_state(env), "poses": env.scene.pack_poses(), "prompt": prompt}
        env.take_action(action)
        if model.record and env.take_action_cnt > count:  # no action runs once the episode is over
            model.steps.append(step)
            model.final_state = joint_state(env)
