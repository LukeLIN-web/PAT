"""One LIBERO-Plus episode, started by libero/run.py: python libero/plus_episode.py <dir with task.json> --port P [--alone] [--record-frames]

Writes <dir>/result.json, and with --record-frames <dir>/frames.npz if the episode is kept: it succeeded and pi0.5 took every action.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np
from client import MAX_STEPS, WAIT_ACTION, WAIT_STEPS, Agent, images, make_env, robot_state
from libero.libero import benchmark
from libero_max.env_factory import PLACEMENT_FAILURE, install_stable_camera_render, prime_offscreen_renderer
from libero_max.libero_backend import LiberoMujocoBackend

SEED = 7
RESETS = 10


def load_task(suite_name, name):
    """The task and its first initial state. LIBERO-Plus reads the perturbation from the task's name."""
    suite = benchmark.get_benchmark_dict()[suite_name](task_order_index=0)
    task = benchmark.Task(name=name, language=benchmark.grab_language_from_filename(suite_name, name + ".bddl"), problem="Libero",
                          problem_folder=suite_name, bddl_file=name + ".bddl", init_states_file=name + ".pruned_init")
    suite.tasks = [task]
    return task, suite.get_task_init_states(0)[0]


def start(env, initial_state):
    for attempt in range(1, RESETS + 1):
        try:
            env.reset()
            break
        except Exception as error:
            if PLACEMENT_FAILURE not in str(error) or attempt == RESETS:
                raise
            env.seed(SEED + attempt)
    env.seed(SEED)
    install_stable_camera_render(env)
    backend = LiberoMujocoBackend(env)
    observation = env.set_init_state(initial_state)
    if prime_offscreen_renderer(env).get("status") == "passed":
        observation = backend.refresh_observation()
    np.random.seed(SEED)
    for _ in range(WAIT_STEPS):
        observation, *_ = env.step(WAIT_ACTION)
    return backend, observation


def run(env, agent, task, initial_state, max_steps, frames):
    backend, observation = start(env, initial_state)
    plan = collections.deque()
    for step in range(max_steps):
        if not plan:
            actions, prompt = agent.act(backend.sim, observation, task.language, WAIT_STEPS + step)
            plan.extend(actions)
        action = plan.popleft()
        if frames is not None:
            for name, value in zip(("image", "wrist_image", "state", "action", "prompt"),
                                   (*images(observation), robot_state(observation).astype(np.float32), action, prompt)):
                frames[name].append(value)
        observation, _, done, _ = env.step(action.tolist())
        if done:
            return True, step + 1
    return False, max_steps


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dir", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--alone", action="store_true")
    parser.add_argument("--record-frames", action="store_true")
    args = parser.parse_args()
    entry = json.loads((args.dir / "task.json").read_text())
    task, initial_state = load_task(entry["suite"], entry["task"])
    frames = collections.defaultdict(list) if args.record_frames else None
    env = make_env(task, SEED)
    try:
        agent = Agent(args.port, args.alone, entry["id"], SEED)
        try:
            success, steps = run(env, agent, task, initial_state, MAX_STEPS[entry["suite"]], frames)
        finally:
            agent.close()
    finally:
        env.close()
    agent.check_calls()
    kept = success and agent.tool_replies == 0
    if frames is not None and kept:
        np.savez_compressed(args.dir / "frames.npz", **frames)
    (args.dir / "result.json").write_text(json.dumps(
        {**entry, "instruction": task.language, "success": success, "steps": steps, "tool_replies": agent.tool_replies, "kept": kept}) + "\n")


if __name__ == "__main__":
    main()
