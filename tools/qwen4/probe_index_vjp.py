"""Tiny MLX probes for Qwen4's integer-index VJP paths; no model weights.

Run `--kind ple` and `--kind sort` in separate fresh R5 qualification folders.
Each compares the unmodified forward with a stop-gradient variant on the same
small module and attempts one backward pass. No optimizer is constructed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
import traceback

import qualify


def gradient(model, x, **model_kwargs):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    def loss_fn(active):
        output = active(x, **model_kwargs)
        return mx.mean(output.astype(mx.float32) ** 2)

    loss, grads = nn.value_and_grad(model, loss_fn)(model)
    mx.eval(loss, grads)
    flat = list(tree_flatten(grads))
    finite = math.isfinite(float(loss.item())) and all(
        bool(mx.all(mx.isfinite(value)).item()) for _, value in flat)
    changed_b = sum(name.endswith(".lora_b") and bool(mx.any(value != 0).item())
                    for name, value in flat)
    return {"loss": float(loss.item()), "finite": finite,
            "nonzero_lora_b_gradients": changed_b,
            "gradient_tensors": len(flat)}


def attempted_gradient(model, x, **model_kwargs):
    try:
        return {"passed": True, **gradient(model, x, **model_kwargs)}
    except Exception as exc:
        return {"passed": False, "error_type": type(exc).__name__,
                "error": str(exc)}


def equal_forward(before, after):
    import mlx.core as mx

    mx.eval(before, after)
    return bool(mx.all(before == after).item())


def ple_probe():
    """Contrast official checkpoint with an IDs-closed-over variant."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.tuner.lora import LoRALinear
    from mlx_lm.tuner.trainer import grad_checkpoint

    class TinyPLE(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(32, 32, bias=False)
            self.table = nn.Embedding(17, 32)
            self.freeze()
            self.proj = LoRALinear.from_base(self.proj, r=4, scale=2, dropout=0)

        def __call__(self, x, *, ids):
            return self.proj(x) + self.table(ids)

    model = TinyPLE()
    x = mx.random.normal((1, 40, 32))
    ids = mx.arange(40, dtype=mx.int32)[None, :] % 17
    original = type(model).__call__
    baseline_forward = model(x, ids=ids)
    no_checkpoint = attempted_gradient(model, x, ids=ids)
    grad_checkpoint(model)
    try:
        official_forward = model(x, ids=ids)
        official = attempted_gradient(model, x, ids=ids)
    finally:
        type(model).__call__ = original

    def closed_over_ids(active, *args, **kwargs):
        ids = mx.stop_gradient(kwargs.pop("ids"))

        def inner(params, *inner_args, **inner_kwargs):
            active.update(params)
            return original(active, *inner_args, ids=ids, **inner_kwargs)

        return mx.checkpoint(inner)(active.trainable_parameters(), *args, **kwargs)

    type(model).__call__ = closed_over_ids
    try:
        repaired_forward = model(x, ids=ids)
        repaired = attempted_gradient(model, x, ids=ids)
    finally:
        type(model).__call__ = original

    parity = (equal_forward(baseline_forward, official_forward) and
              equal_forward(baseline_forward, repaired_forward))
    reproduced = not official["passed"] and "[gather]" in official.get("error", "")
    succeeded = repaired["passed"] and repaired["finite"] and \
        repaired["nonzero_lora_b_gradients"] >= 1
    return {"schema": "research5.qwen4-ple-checkpoint-probe.v1",
            "status": "passed" if (parity and reproduced and succeeded and no_checkpoint["passed"])
                      else "inconclusive",
            "module": "tiny frozen embedding + LoRA linear, 40 token IDs",
            "no_checkpoint": no_checkpoint, "official_checkpoint": official,
            "stopped_ids_checkpoint": repaired,
            "forward_bit_identical": parity,
            "baseline_gather_failure": reproduced,
            "stopped_ids_vjp_passed": succeeded,
            "optimizer_updates": 0}


def sort_probe():
    """Contrast pinned SwitchGLU sorting with the opt-in R5 sort patch."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.layers.moe import SwitchGLU
    from mlx_lm.tuner.lora import LoRALinear, LoRASwitchLinear

    class TinyMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.pre = nn.Linear(32, 32, bias=False)
            self.router = nn.Linear(32, 4, bias=False)
            self.moe = SwitchGLU(32, 32, 4)
            for name in ("gate_proj", "up_proj", "down_proj"):
                base = getattr(self.moe, name)
                setattr(self.moe, name, base.to_quantized(group_size=32, bits=4))
            self.freeze()
            self.pre = LoRALinear.from_base(self.pre, r=4, scale=2, dropout=0)
            for name in ("gate_proj", "up_proj", "down_proj"):
                base = getattr(self.moe, name)
                setattr(self.moe, name, LoRASwitchLinear.from_base(
                    base, r=4, scale=2, dropout=0))

        def __call__(self, x):
            h = self.pre(x)
            indices = mx.argpartition(-self.router(h), 1, axis=-1)[..., :2]
            return self.moe(h, mx.stop_gradient(indices))

    model = TinyMoE()
    x = mx.random.normal((1, 40, 32))
    baseline_forward = model(x)
    baseline = attempted_gradient(model, x)
    patch = qualify.install_training_patch()
    repaired_forward = model(x)
    repaired = attempted_gradient(model, x)
    parity = equal_forward(baseline_forward, repaired_forward)
    reproduced = not baseline["passed"] and "[gather]" in baseline.get("error", "")
    succeeded = repaired["passed"] and repaired["finite"] and \
        repaired["nonzero_lora_b_gradients"] >= 4
    return {"schema": "research5.qwen4-gather-sort-probe.v1",
            "status": "passed" if parity and reproduced and succeeded else "inconclusive",
            "module": "tiny 4-bit SwitchGLU with LoRA prelayer, 40×2 routed indices",
            "baseline": baseline, "stopped_indices": repaired,
            "forward_bit_identical": parity,
            "baseline_gather_failure": reproduced,
            "patched_vjp_passed": succeeded,
            "nonzero_lora_b_gradients": repaired.get("nonzero_lora_b_gradients", 0),
            "patch_sha256": patch["sha256"], "optimizer_updates": 0}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("ple", "sort"), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    output = qualify.new_output(args.run_dir)
    started = time.perf_counter()
    receipt = {"schema": "research5.qwen4-index-vjp-probe-run.v1",
               "kind": args.kind, "started_utc": qualify.utc(),
               "status": "in_progress", "optimizer_updates": 0,
               "model_weights_loaded": False}
    try:
        import mlx.core as mx

        receipt["host"] = qualify.host_check()
        receipt["lora_runtime"] = qualify.inspect_lora_runtime()
        mx.random.seed(20261206)
        probe = ple_probe() if args.kind == "ple" else sort_probe()
        receipt.update(probe)
        receipt["wall_seconds"] = time.perf_counter() - started
        receipt["finished_utc"] = qualify.utc()
        qualify.write_once(output / "RESULT.json", receipt)
        return 0 if receipt["status"] == "passed" else 3
    except Exception as exc:
        receipt.update(status="failed", error_type=type(exc).__name__,
                       error=str(exc), traceback=traceback.format_exc(limit=8),
                       wall_seconds=time.perf_counter() - started,
                       finished_utc=qualify.utc())
        qualify.write_once(output / "RESULT.json", receipt)
        print(json.dumps({"status": "failed", "error": str(exc),
                          "result": str(output / "RESULT.json")}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
