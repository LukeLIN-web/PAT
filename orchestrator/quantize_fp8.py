"""Quantize a merged model the way Qwen/Qwen3.8-27B-FP8 is quantized: python orchestrator/quantize_fp8.py <merged dir> <out dir>"""

import json
import pathlib
import shutil
import sys
from collections import defaultdict

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

INDEX = "model.safetensors.index.json"
SCALE = 1.0 / torch.finfo(torch.float8_e4m3fn).max


def tensors(directory):
    """{tensor name: (open file, file name, dtype)}"""
    out = {}
    for path in sorted(directory.glob("*.safetensors")):
        f = safe_open(path, "pt")
        out.update((name, (f, path.name, f.get_slice(name).get_dtype())) for name in f.keys())
    return out


def quantize(w, block):
    """fp8 weight and one bf16 scale per block, computed in fp32."""
    rows, cols = w.shape
    blocks = w.float().reshape(rows // block[0], block[0], cols // block[1], block[1])
    scale = blocks.abs().amax(dim=(1, 3)) * SCALE
    return (blocks / scale[:, None, :, None]).to(torch.float8_e4m3fn).reshape(rows, cols), scale.to(torch.bfloat16)


def main():
    model, out = map(pathlib.Path, sys.argv[1:])
    like = pathlib.Path(snapshot_download("Qwen/Qwen3.8-27B-FP8"))
    config = json.loads((like / "config.json").read_text())["quantization_config"]
    source, reference = tensors(model), tensors(like)
    shards = defaultdict(list)
    for name in source:
        shards[(reference.get(name) or source[name])[1]].append(name)
    out.mkdir(parents=True, exist_ok=True)
    weight_map, size = {}, 0
    for shard, names in sorted(shards.items()):
        block = {}
        for name in names:
            w = source[name][0].get_tensor(name)
            if name in reference and reference[name][2] == "F8_E4M3":
                block[name], block[name + "_scale_inv"] = quantize(w, config["weight_block_size"])
            else:
                block[name] = w
        save_file(block, out / shard, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(block, shard))
        size += sum(t.numel() * t.element_size() for t in block.values())
    (out / INDEX).write_text(json.dumps({"metadata": {"total_size": size}, "weight_map": weight_map}, indent=2))
    for path in model.iterdir():
        if path.is_file() and path.suffix != ".safetensors" and path.name != INDEX:
            shutil.copy(path, out)
    (out / "config.json").write_text(json.dumps(json.loads((model / "config.json").read_text()) | {"quantization_config": config}, indent=2) + "\n")


if __name__ == "__main__":
    main()
