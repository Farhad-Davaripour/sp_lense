"""Model-free PLE checkpoint VJP/forward probe for the pinned R5 MLX runtime.

This runs one tiny LoRA gradient with no checkpoint, official checkpointing,
and the exact hash-pinned R5 PLE checkpoint wrapper. No model weights,
optimizer, adapter, or external data are used.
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


def attempt_gradient(model, x, ids):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    def loss_fn(active):
        return mx.mean(active(x, ids=ids).astype(mx.float32) ** 2)

    try:
        loss, gradients = nn.value_and_grad(model, loss_fn)(model)
        mx.eval(loss, gradients)
        flat = list(tree_flatten(gradients))
        finite = math.isfinite(float(loss.item())) and all(
            bool(mx.all(mx.isfinite(value)).item()) for _, value in flat)
        nonzero_b = sum(name.endswith(".lora_b") and bool(mx.any(value != 0).item())
                        for name, value in flat)
        return {"passed": True, "loss": float(loss.item()), "finite": finite,
                "gradient_tensors": len(flat), "nonzero_lora_b_gradients": nonzero_b}
    except Exception as exc:
        return {"passed": False, "error_type": type(exc).__name__, "error": str(exc)}


def probe() -> dict:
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
    reference = model(x, ids=ids)
    mx.eval(reference)
    no_checkpoint = attempt_gradient(model, x, ids)

    grad_checkpoint(model)
    try:
        official_forward = model(x, ids=ids)
        mx.eval(official_forward)
        official = attempt_gradient(model, x, ids)
    finally:
        type(model).__call__ = original

    restore = qualify.enable_gradient_checkpointing([model], ple_patch=True)
    try:
        patched_forward = model(x, ids=ids)
        mx.eval(patched_forward)
        patched = attempt_gradient(model, x, ids)
    finally:
        restore()

    forward_equal = (bool(mx.all(reference == official_forward).item()) and
                     bool(mx.all(reference == patched_forward).item()))
    original_failed = not official["passed"] and "[gather]" in official.get("error", "")
    repaired = patched["passed"] and patched["finite"] and \
        patched["nonzero_lora_b_gradients"] >= 1
    loss_equal = (no_checkpoint["passed"] and repaired and
                  no_checkpoint["loss"] == patched["loss"])
    return {"schema": "research5.qwen4-ple-checkpoint-probe.v1",
            "status": "passed" if forward_equal and original_failed and repaired and loss_equal
                      else "inconclusive",
            "module": "tiny frozen embedding + LoRA linear, 40 token IDs",
            "no_checkpoint": no_checkpoint, "official_checkpoint": official,
            "stopped_ids_checkpoint": patched,
            "forward_bit_identical": forward_equal,
            "loss_identical": loss_equal,
            "baseline_gather_failure": original_failed,
            "stopped_ids_vjp_passed": repaired,
            "ple_patch_sha256": qualify.PLE_PATCH_SHA256,
            "optimizer_updates": 0, "model_weights_loaded": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    output = qualify.new_output(parser.parse_args().run_dir)
    started = time.perf_counter()
    receipt = {"schema": "research5.qwen4-ple-checkpoint-probe.v1",
               "status": "in_progress", "started_utc": qualify.utc(),
               "optimizer_updates": 0, "model_weights_loaded": False}
    try:
        import mlx.core as mx

        receipt["host"] = qualify.host_check()
        receipt["lora_runtime"] = qualify.inspect_lora_runtime()
        mx.random.seed(20261206)
        receipt.update(probe())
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
