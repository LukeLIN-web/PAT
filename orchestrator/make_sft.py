"""Turn robolab/eval.sh runs into the orchestrator's training data: every orchestrator call of the successful episodes.

  python orchestrator/make_sft.py runs/collect [<OUT> ...] --out data/orchestrator

Writes <out>/orchestrator.json (LLaMA-Factory sharegpt samples; images stay in the run directories) and <out>/dataset_info.json.
"""

import argparse
import collections
import json
import pathlib


def sample(call, log_dir):
    """One logged call as chat messages, the reply as the last assistant turn."""
    messages, images = [], []
    for m in call["messages"]:
        content = m["content"]
        if isinstance(content, list):
            text = ""
            for part in content:
                if part["type"] == "image_url":
                    images.append(str((log_dir / part["image_url"]["url"]).resolve(strict=True)))
                    text += "<image>"
                else:
                    text += part["text"]
            content = text
        messages.append({"role": m["role"], "content": content})
    messages.append({"role": "assistant", "content": call["response"]})
    if sum(m["content"].count("<image>") for m in messages) != len(images):
        raise ValueError(f"{log_dir}: <image> in the text of a call")
    return {"messages": messages, "images": images}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", metavar="OUT", type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    args = ap.parse_args()
    samples, episodes, tasks = [], 0, collections.Counter()
    for run in args.runs:
        for path in sorted(run.glob("episodes/*/ep*.json")):
            episode = json.loads(path.read_text())
            episodes += 1
            if not episode["success"]:
                continue
            tasks[episode["task"]] += 1
            parts = pathlib.PurePath(episode["agent_log_dir"]).parts
            log_dir = run.joinpath(*parts[len(parts) - 1 - parts[::-1].index("orchestrator"):])   # a moved run still resolves
            for line in (log_dir / "vlm_calls.jsonl").read_text().splitlines():
                call = json.loads(line)
                if not call["error"] and (call["response"] or "").strip() and call["finish_reason"] != "length":
                    samples.append(sample(call, log_dir))
    if not samples:
        raise SystemExit("no orchestrator calls of successful episodes")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "orchestrator.json").write_text(json.dumps(samples, ensure_ascii=False))
    (args.out / "dataset_info.json").write_text(json.dumps({"orchestrator": {
        "file_name": "orchestrator.json", "formatting": "sharegpt", "columns": {"messages": "messages", "images": "images"},
        "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"}}},
        indent=2))
    print(f"{len(samples)} calls from {sum(tasks.values())} successful of {episodes} episodes, {len(tasks)} tasks -> {args.out}")


if __name__ == "__main__":
    main()
