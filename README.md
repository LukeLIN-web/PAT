# PAT: A Local Physical Agent That Teaches Its Own VLA

[Project page](https://lukelin-web.github.io/pat-website/) · [Paper](https://arxiv.org/abs/2612.04896) · Weights: [orchestrator](https://huggingface.co/juyil/PAT-orchestrator) ([GGUF](https://huggingface.co/juyil/PAT-orchestrator-GGUF)), [π0.5](https://huggingface.co/juyil/PAT-pi05) · Data: [π0.5 episodes](https://huggingface.co/datasets/juyil/PAT-pi05-data)

## Install

```bash
git clone --recursive https://github.com/LukeLIN-web/PAT && cd PAT
export HF_TOKEN=...   # with access to facebook/sam3
bash scripts/setup.sh  # needs uv, git-lfs and CUDA 12
```

## Evaluate

`GPUS` lists 48 GB cards: orchestrator, Molmo2, tools, then one or more simulators. `ALONE=1` runs π0.5 without the orchestrator, on `GPUS=<tools>,<simulator>,...`. Each script's header lists its options.

On a 24 GB card, serve the orchestrator with [llama.cpp](https://github.com/ggml-org/llama.cpp) and leave its card out of `GPUS`:

```bash
llama-server -hf juyil/PAT-orchestrator-GGUF:Q4_K_M -c 8192 -np 1 --chat-template-kwargs '{"enable_thinking": false}'
export VLM_BASE_URL=http://127.0.0.1:8080/v1 VLM_MODEL=orchestrator   # in the shell that runs the evaluation
```

```bash
export GPUS=0,1,2,3

# RoboVoLo, Robolab-Vague, RoboLab-120
OUT=runs/robovolo bash robolab/eval.sh 3 robovolo
OUT=runs/robolab-vague INSTRUCTION_TYPE=vague bash robolab/eval.sh 3 robolab-120
OUT=runs/robolab-120 bash robolab/eval.sh 3 robolab-120

# RoboLab-Gen-729 (--n 81 for Gen-243)
for s in 2 3 4; do
  envs/RoboLab/.venv/bin/python robolab/make_tasks.py --out tasks/gen729-$s --n 243 --seed $s --object-pool configs/object_pool.json
  TASK_DIR=tasks/gen729-$s SHIFT_CM=10 YAW=1 SEED=$s MAX_EPISODE_S=30 OUT=runs/gen729-$s bash robolab/eval.sh 1 $(cat tasks/gen729-$s/tasks.txt)
done
python robolab/score.py runs/gen729-*

# MolmoSpaces
PI05=molmospaces bash scripts/setup.sh weights && bash scripts/setup_molmospaces.sh
OUT=runs/molmospaces bash molmospaces/eval.sh

# LIBERO-Plus, LIBERO-MAX Lite
PI05=libero bash scripts/setup.sh weights && bash scripts/setup_libero.sh
OUT=runs/libero-plus bash libero/eval_plus.sh
OUT=runs/libero-max bash libero/eval_max.sh

# DOMINO
PI05=domino bash scripts/setup.sh weights && bash scripts/setup_domino.sh
GPUS=0,1 OUT=runs/domino bash domino/eval.sh

# LADDER: RoboLab-Long, SimplerEnv-Long, RobotArena-∞-Long
bash scripts/setup_ladder.sh
OUT=runs/robolab-long bash ladder/eval_robolab_long.sh all
GPUS=0,1 OUT=runs/simplerenv-long bash ladder/eval_widowx.sh simplerenv_long all
GPUS=0,1 OUT=runs/robotarena-long bash ladder/eval_widowx.sh robotarena_long all
```

## Real robot

The orchestrator runs as a proxy in front of your own π0.5 server, and the robot client connects to the proxy instead. A 24 GB card holds the orchestrator (`Q3_K_M`) and π0.5 together; on a card of its own, use `Q4_K_M`. If the `llama-server` log says `out of memory`, its answers are wrong: free some memory and restart it.

```bash
uv venv --python 3.11 envs/orchestrator && uv pip install --python envs/orchestrator/bin/python -e third_party/VoLoAgent

# orchestrator, port 8080
llama-server -hf juyil/PAT-orchestrator-GGUF:Q3_K_M -c 8192 -np 1 --chat-template-kwargs '{"enable_thinking": false}'

# your π0.5, port 8000, from openpi
XLA_PYTHON_CLIENT_MEM_FRACTION=0.30 uv run scripts/serve_policy.py policy:checkpoint --policy.config=<config> --policy.dir=<checkpoint>

# proxy, port 8001; --check-interval is 5.3 s of control steps, 160 at 30 Hz
VLM_API_KEY=none envs/orchestrator/bin/vlm-orchestrator --vla-port 8000 --host 127.0.0.1 --port 8001 \
  --mode subgoal --failure-monitor vlm --recovery-mode replan --vlm-base-url http://127.0.0.1:8080/v1 --vlm-model orchestrator \
  --check-interval 160 --subgoal-table subgoals.txt --end-episode-when-done --defer-subgoal-until-release 5 \
  --log-dir runs/real --robolab-output-dir ""
```

`subgoals.txt` lists the instructions your π0.5 was trained on:

```
The robot can execute only the following instructions:
- Put the pink cube on the table.
- Put the pink cube on the white box.
Every subgoal must be exactly one of these, copied word for word including the final period.
```

The client loop, with openpi's [`openpi-client`](https://github.com/Physical-Intelligence/openpi/tree/main/packages/openpi-client) and a new connection for each episode:

```python
from openpi_client.websocket_client_policy import WebsocketClientPolicy

policy = WebsocketClientPolicy("127.0.0.1", 8001)
step = 0
while True:
    obs = observation()                                  # what your π0.5 takes, with the whole task as "prompt"
    obs["observation/exterior_image_1_left_raw"] = scene  # uint8 RGB, 640 pixels wide, for the orchestrator
    obs["observation/wrist_image_left_raw"] = wrist
    obs["__step"] = step                                 # control steps executed so far
    obs["__gripper_closed"] = gripper_closed()
    reply = policy.infer(obs)                            # can take seconds: hold the arm still
    if reply.get("__episode_done"):
        break
    step += execute(reply["actions"])                    # returns the number of steps executed
```

## Self-bootstrap π0.5

```bash
bash scripts/setup_droid.sh data/droid   # DROID 1.0.1, 1.8 TB

# collect with the frozen π0.5 and keep the successes it reached alone
envs/RoboLab/.venv/bin/python robolab/make_tasks.py --out tasks/bootstrap --n 200 --seed 0
TASK_DIR=tasks/bootstrap SHIFT_CM=10 YAW=1 RECORD_FRAMES=runs/bootstrap/frames PI05=gs://openpi-assets-simeval/pi05_droid_jointpos \
  OUT=runs/bootstrap bash robolab/eval.sh 10 $(cat tasks/bootstrap/tasks.txt)
envs/RoboLab/.venv/bin/python executor/kept_episodes.py runs/bootstrap --out runs/bootstrap/kept

# fine-tune
export HF_LEROBOT_HOME=$PWD/data/lerobot OPENPI_DATA_HOME=$PWD/envs/openpi_cache XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
envs/openpi/.venv/bin/python executor/train_droid.py to-lerobot --manifest runs/bootstrap/kept/manifest.jsonl --frames runs/bootstrap/frames --repo-id pat/robolab
envs/openpi/.venv/bin/python executor/train_droid.py train --repo-id pat/robolab --exp-name robolab --root runs/train --droid-dir data/droid
```

`PI05=<checkpoint>` evaluates it. MolmoSpaces: `OUT=runs/molmospaces-collect bash molmospaces/collect.sh`, then `to-lerobot` with `--manifest runs/molmospaces-collect/kept/manifest.jsonl --frames runs/molmospaces-collect/frames --repo-id pat/molmospaces`, and `train` with `--repo-id pat/robolab,pat/molmospaces`.

## Distill the orchestrator

```bash
bash scripts/setup.sh train

# collect with a teacher behind an OpenAI-compatible API
export VLM_BASE_URL=... VLM_MODEL=... VLM_API_KEY=...
OUT=runs/teacher SHIFT_CM=10 YAW=1 GIVE_UP=15 bash robolab/eval.sh 40 $(cat configs/robolab_train_tasks.txt)
OUT=runs/teacher-recovery INJECT="drop displace" SEED=1 MAX_EPISODE_S=40 SHIFT_CM=10 YAW=1 GIVE_UP=15 bash robolab/eval.sh 20 $(cat configs/robolab_train_tasks.txt)

python orchestrator/make_sft.py runs/teacher runs/teacher-recovery --out data/orchestrator
GPUS=0,1,2,3 bash orchestrator/train.sh data/orchestrator checkpoints/my-orchestrator
```

`ORCHESTRATOR=checkpoints/my-orchestrator/fp8` evaluates it.

## Citation

```bibtex
@misc{lin2026pat,
  title         = {{PAT}: A Local Physical Agent That Teaches Its Own {VLA}},
  author        = {Lin, Juyi and Ma, Siyuan and Qi, Yu and Luo, Jingwu and Yang, Xiaomeng and
                   Yang, Chence and Fang, Sen and Yuan, Geng and Wang, Yanzhi},
  year          = {2026},
  eprint        = {2612.04896},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.04896}
}
```

## Acknowledgements

We build our code on [VoLo](https://github.com/NVlabs/VoLoAgent), with [openpi](https://github.com/Physical-Intelligence/openpi), [RoboLab](https://github.com/NVlabs/RoboLab), [GraspGen](https://github.com/NVlabs/GraspGen), [SAM3](https://github.com/facebookresearch/sam3), [cuRobo](https://github.com/NVlabs/curobo) and [Molmo2](https://huggingface.co/allenai/Molmo2-8B).

## License

Code and orchestrator weights: Apache-2.0. π0.5 weights: [Gemma terms](https://ai.google.dev/gemma/terms). Data: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
