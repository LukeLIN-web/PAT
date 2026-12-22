"""PAT's orchestrator loop inside a benchmark's own evaluation process, for robots without grasp / place tools.

One VoloSubgoal object per episode: VoLoAgent's SubgoalStrategy decomposes the task, checks the current subgoal
every VOLO_CHECK_INTERVAL steps and replans on failure; instruction() returns the sentence the policy should follow now.

Environment: VLM_BASE_URL, VLM_MODEL, VLM_API_KEY (default EMPTY), VOLO_CHECK_INTERVAL (control steps),
VOLO_ORCH_LOG_DIR (optional; one <pid>-<uuid>.jsonl per episode with every change of subgoal or plan).
"""
import json
import os
import sys
import types
import uuid
from pathlib import Path

import openai

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "VoLoAgent"))
from vlm_orchestrator.strategies.base import SessionState, StrategyContext  # noqa: E402
from vlm_orchestrator.strategies.subgoal import SubgoalConfig, SubgoalStrategy  # noqa: E402

LOG_DIR = os.environ.get("VOLO_ORCH_LOG_DIR")
_openai = openai.OpenAI(base_url=os.environ["VLM_BASE_URL"], api_key=os.environ.get("VLM_API_KEY", "EMPTY"))


def _create(**kwargs):
    # SubgoalStrategy turns a failed request into a one-step plan; SystemExit stops the run instead.
    try:
        return _openai.chat.completions.create(**kwargs)
    except Exception as error:
        raise SystemExit(f"orchestrator request failed: {error}") from error


_client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=lambda **kwargs: _create(**kwargs))))
_Strategy = type(SubgoalStrategy.__name__, (SubgoalStrategy,), {"client": property(lambda _: _client)})


class VoloSubgoal:
    ctx = StrategyContext(vlm=None)
    config = SubgoalConfig(check_mode="vlm", check_interval=int(os.environ["VOLO_CHECK_INTERVAL"]), subgoal_timeout=9999,
                           vlm_model=os.environ["VLM_MODEL"], vlm_temperature=0.0)

    def __init__(self) -> None:
        self.strategy = _Strategy(self.ctx, self.config, failure_monitor="vlm", recovery_mode="replan")
        self.session = SessionState()
        self.plan: list[str] = []
        self.command: str | None = None
        self.subgoal_idx = 0
        self.log_path = Path(LOG_DIR, f"{os.getpid()}-{uuid.uuid4().hex}.jsonl") if LOG_DIR else None

    def instruction(self, obs: dict) -> str:
        """obs: the task's own sentence under "instruction", the control step under "step", the main RGB image under images.main."""
        self.session.episode_step = obs["step"]
        volo_obs, session = self.strategy.process(
            {self.ctx.prompt_key: obs["instruction"], self.ctx.image_key: obs["images"]["main"]}, self.session)
        session.flush_actions = False
        session.log_entries.clear()
        session.metric_entries.clear()
        session.infer_count += 1
        self.session = session
        command = volo_obs.get(self.ctx.prompt_key) or obs["instruction"]
        self._record(obs["step"], command)
        return command

    def _record(self, step: int, command: str) -> None:
        plan = [str(subgoal) for subgoal in self.session.subgoals]
        index = int(self.session.current_subgoal_idx)
        if (command, plan, index) == (self.command, self.plan, self.subgoal_idx):
            return
        self.command, self.plan, self.subgoal_idx = command, plan, index
        if self.log_path:
            with self.log_path.open("a") as f:
                f.write(json.dumps({"step": step, "command": command, "subgoal_idx": index, "subgoals": plan}) + "\n")
