"""Merge a LoRA adapter into its base model: python orchestrator/merge_lora.py <adapter dir> <out dir>"""

import json
import pathlib
import shutil
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

adapter, out = map(pathlib.Path, sys.argv[1:])
base = json.loads((adapter / "adapter_config.json").read_text())["base_model_name_or_path"]
model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.float32)
model = PeftModel.from_pretrained(model, str(adapter), torch_device="cpu").merge_and_unload()
model.to(torch.bfloat16).save_pretrained(out)
AutoProcessor.from_pretrained(adapter).save_pretrained(out)
shutil.copy(pathlib.Path(__file__).resolve().parents[1] / "configs/qwen3_5_nothink.jinja", out / "chat_template.jinja")
