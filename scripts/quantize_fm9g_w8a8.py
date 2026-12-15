"""Convert the single-file FM9G Qwen2 checkpoint to W8A8 and verify each shard."""

import argparse
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
QUANTIZATION_CONFIG = {
    "quant_method": "compressed-tensors",
    "quantization_status": "compressed",
    "format": "int-quantized",
    "ignore": ["lm_head"],
    "config_groups": {
        "group_0": {
            "targets": ["Linear"],
            "format": "int-quantized",
            "weights": {
                "num_bits": 8,
                "type": "int",
                "strategy": "channel",
                "symmetric": True,
                "dynamic": False,
            },
            "input_activations": {
                "num_bits": 8,
                "type": "int",
                "strategy": "token",
                "symmetric": True,
                "dynamic": True,
            },
        }
    },
}


def quantize(weight):
    """Quantize each output channel independently, bounding the FP32 workspace."""
    values = torch.empty_like(weight, dtype=torch.int8)
    scales = torch.empty((weight.size(0), 1), dtype=torch.float32)
    for start in range(0, weight.size(0), 1024):
        rows = slice(start, start + 1024)
        block = weight[rows].float()
        scale = block.abs().amax(dim=1, keepdim=True).div_(127)
        scale.masked_fill_(scale == 0, 1)
        scales[rows] = scale
        values[rows] = block.div_(scale).round_().clamp_(-127, 127)
    return values, scales


def measure(weight, values, scales):
    """Compare dequantized FP32 values with the original BF16 tensor."""
    if not torch.isfinite(scales).all() or not (scales > 0).all():
        raise ValueError("Invalid quantization scale.")
    dot = original_sq = restored_sq = abs_sum = error_sq = max_error = 0.0
    for start in range(0, weight.size(0), 1024):
        rows = slice(start, start + 1024)
        original = weight[rows].float()
        restored = values[rows].float().mul_(scales[rows])
        dot += (original * restored).sum(dtype=torch.float64).item()
        original_sq += original.square().sum(dtype=torch.float64).item()
        restored_sq += restored.square().sum(dtype=torch.float64).item()
        error = restored.sub_(original).abs_()
        abs_sum += error.sum(dtype=torch.float64).item()
        error_sq += error.square().sum(dtype=torch.float64).item()
        max_error = max(max_error, error.max().item())
    return dict(
        elements=weight.numel(),
        dot=dot,
        original_sq=original_sq,
        restored_sq=restored_sq,
        abs_sum=abs_sum,
        error_sq=error_sq,
        max_abs_error=max_error,
    )


def summarize(records):
    """Aggregate by element count and vector norms across all selected matrices."""
    totals = {key: sum(r[key] for r in records) for key in records[0]}
    norm = math.sqrt(totals["original_sq"] * totals["restored_sq"])
    return {
        "elements": totals["elements"],
        "cosine": totals["dot"] / norm if norm else None,
        "mae": totals["abs_sum"] / totals["elements"],
        "rmse": math.sqrt(totals["error_sq"] / totals["elements"]),
        "max_abs_error": max(r["max_abs_error"] for r in records),
    }


def convert(source, output, config):
    layers = config["num_hidden_layers"]
    projections = {
        f"model.layers.{layer}.{name}.weight"
        for layer in range(layers)
        for name in PROJECTIONS
    }
    shards = [[] for _ in range(math.ceil(layers / 4))]
    weight_map = {}
    records = {}
    total_size = 0
    with safe_open(source / "model.safetensors", framework="pt") as model:
        if not projections.issubset(model.keys()):
            raise ValueError("Missing FM9G projection weights.")
        for name in model.keys():
            layer = int(name.split(".")[2]) if name.startswith("model.layers.") else 0
            shards[layer // 4].append(name)

        for number, names in enumerate(shards, 1):
            filename = f"model-{number:05d}-of-{len(shards):05d}.safetensors"
            tensors = {}
            for name in names:
                weight = model.get_tensor(name)
                if weight.dtype != torch.bfloat16:
                    raise ValueError(f"Expected a BF16 tensor for `{name}`.")
                if name in projections:
                    tensors[name], tensors[name + "_scale"] = quantize(weight)
                else:
                    tensors[name] = weight
            save_file(tensors, output / filename, metadata={"format": "pt"})
            total_size += sum(t.nbytes for t in tensors.values())
            weight_map.update(dict.fromkeys(tensors, filename))
            del tensors

            with safe_open(output / filename, framework="pt") as saved:
                for name in names:
                    original = model.get_tensor(name)
                    actual = saved.get_tensor(name)
                    if name in projections:
                        scale = saved.get_tensor(name + "_scale")
                        records[name] = measure(original, actual, scale)
                    elif not torch.equal(original, actual):
                        raise ValueError(f"Unexpected difference in `{name}`.")
            print(f"Verified {filename}", flush=True)

    index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (output / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    config["quantization_config"] = QUANTIZATION_CONFIG
    (output / "config.json").write_text(json.dumps(config, indent=2))
    for filename in (
        "tokenization_fm9g.py",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "added_tokens.json",
        "special_tokens_map.json",
        "generation_config.json",
    ):
        shutil.copyfile(source / filename, output / filename)
    return {
        "source": str(source),
        "weight_bytes": total_size,
        "quantized_matrices": len(records),
        "preserved_tensors": len(weight_map) - 2 * len(records),
        "overall": summarize(list(records.values())),
        "by_projection": {
            proj: summarize(
                [r for k, r in records.items() if k.endswith(proj + ".weight")]
            )
            for proj in PROJECTIONS
        },
        "by_tensor": {k: summarize([r]) for k, r in records.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.report.exists():
        parser.error("Choose new paths for `--output` and `--report`.")
    config = json.loads((args.source / "config.json").read_text())
    if config["model_type"] != "qwen2" or config.get("quantization_config"):
        parser.error("Expected an unquantized FM9G checkpoint in Qwen2 format.")
    with TemporaryDirectory(dir=args.output.parent, prefix=".fm9g-") as temp:
        staging = Path(temp)
        report = convert(args.source, staging, config)
        with args.report.open("x") as file:
            json.dump(report, file, indent=2, allow_nan=False)
        staging.rename(args.output)
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
