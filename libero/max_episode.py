"""One episode of a LIBERO-MAX pair, started by libero/run.py: python libero/max_episode.py <dir with case.json> <base | dynamic> --port P [--alone]

The Dynamic episode executes the Base episode's actions until the event. Appends its trace to <dir>/<base | dynamic>.jsonl.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np
from client import ACTIONS_PER_REQUEST, MAX_STEPS, WAIT_ACTION, WAIT_STEPS, Agent, make_env
from libero.libero import benchmark
from libero_max.cosmos_integration import CosmosInterventionEnv
from libero_max.pro_runtime import wrap_case_env
from libero_max.scenario import validate_scenario_collection
from libero_max.substrate import load_case_task

ARMS = {"base": "control", "dynamic": "intervention"}


def run(env, agent, initial_state, max_steps, base_actions):
    env.reset()
    observation = env.set_init_state(initial_state)
    for _ in range(WAIT_STEPS):
        observation, *_ = env.step(WAIT_ACTION)
    plan = collections.deque()
    for step in range(max_steps):
        if not plan:
            instruction = env.runtime.current_instruction
            replay = base_actions is not None and not env.runtime.applied
            if replay and agent.alone:
                agent.requests += 1
            else:   # the orchestrator follows the episode from its first step
                actions, _ = agent.act(env.backend.sim, observation, instruction, WAIT_STEPS + step)
            if replay:
                actions = np.asarray(base_actions[step], dtype=np.float32)
            env.record_policy_query(actions, instruction=instruction, source="control_replay" if replay else "model")
            plan.extend(actions)
        observation, _, done, _ = env.step(plan.popleft().tolist())
        if done:
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dir", type=Path)
    parser.add_argument("track", choices=ARMS)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--alone", action="store_true")
    args = parser.parse_args()
    case = json.loads((args.dir / "case.json").read_text())
    errors = validate_scenario_collection([case["scenario"]])
    if errors:
        raise ValueError(errors)
    base_actions = None
    if args.track == "dynamic":
        base = json.loads((args.dir / "base.jsonl").read_text())
        base_actions = {query["policy_step"]: query["actions"] for query in base["policy_queries"]}
    task, initial_states = load_case_task(case, benchmark)
    seed, max_steps = case["policy_seed"], MAX_STEPS[case["task_suite_name"]]
    env = wrap_case_env(make_env(task, seed), case)
    env.seed(seed)
    env = CosmosInterventionEnv(
        env=env, task_description=task.language, scenario=case["scenario"], arm=ARMS[args.track], trace_path=args.dir / f"{args.track}.jsonl",
        original_task_index=case["task_index"], init_state_index=case["init_state_index"], warmup_steps=WAIT_STEPS)
    env.configure_episode(task_suite_name=case["task_suite_name"], policy_seed=seed, query_interval=ACTIONS_PER_REQUEST, max_policy_steps=max_steps)
    np.random.seed(seed)
    try:
        agent = Agent(args.port, args.alone, f"{case['case_id']}/{args.track}", seed)
        try:
            success = run(env, agent, initial_states[case["init_state_index"]], max_steps, base_actions)
        finally:
            agent.close()
        env.record_outcome(success)
    finally:
        env.close()
    agent.check_calls()


if __name__ == "__main__":
    main()
