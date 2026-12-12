"""Model-free MLX forward/VJP proof for the R5 gated-delta chunk patch."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
from pathlib import Path
import sys

import game_memory_watchdog
import qualify
from patches import gdn_chunk_checkpoint_v1 as patch


SCHEMA = "research5.qwen4-gdn-chunk-numerical-proof.v1"
ROOT = qualify.STUDY_LOCAL / "game-operations-sft-v2/probes"
CASES = (
    (1, False, False, True, True),
    (127, False, False, True, True),
    (128, False, False, True, True),
    (129, True, False, True, True),
    (255, False, False, False, True),
    (256, True, True, True, True),
    (257, True, True, False, True),
    (257, False, False, True, False),
)
TOLERANCE = 1e-3


def system_telemetry() -> dict:
    try:
        return game_memory_watchdog.system_sample()
    except Exception as exc:
        return {"free_percent": None, "swap_used_mb": None,
                "telemetry_error_type": type(exc).__name__}


def _max_abs(mx, left, right) -> float:
    if left.shape != right.shape:
        raise qualify.GateError("GDN proof tensor shape differs")
    value = float(mx.max(mx.abs(left.astype(mx.float32) -
                                right.astype(mx.float32))).item())
    if not math.isfinite(value):
        raise qualify.GateError("GDN proof difference is nonfinite")
    return value


def one_case(length: int, masked: bool, vector_gate: bool,
             repeated_heads: bool, initial_state: bool, *, mx, recurrent) -> dict:
    key_heads, value_heads = (2, 4) if repeated_heads else (2, 2)
    q = mx.random.normal((1, length, key_heads, 32)) * 0.03
    k = mx.random.normal((1, length, key_heads, 32)) * 0.03
    v = mx.random.normal((1, length, value_heads, 16)) * 0.03
    gate_shape = ((1, length, value_heads, 32) if vector_gate else
                  (1, length, value_heads))
    g = mx.full(gate_shape, 0.999, dtype=mx.float32)
    beta = mx.full((1, length, value_heads), 0.3, dtype=mx.float32)
    state = (mx.random.normal((1, value_heads, 16, 32)) * 0.01
             if initial_state else None)
    mask = ((mx.arange(length) % 7) != 1)[None, :] if masked else None
    inputs = (q, k, v, g, beta) + ((state,) if initial_state else ())
    original = recurrent.gated_delta_ops

    def loss(fn, *values):
        active_state = values[5] if initial_state else None
        y, final = fn(*values[:5], active_state, mask)
        return mx.sum(y[:, -1].astype(mx.float32)) + 0.01 * mx.sum(final)

    before_y, before_state = original(q, k, v, g, beta, state, mask)
    before_grad = mx.grad(lambda *values: loss(original, *values),
                          argnums=tuple(range(len(inputs))))(*inputs)
    mx.eval(before_y, before_state, *before_grad)
    restore, source = patch.install()
    try:
        after_y, after_state = recurrent.gated_delta_ops(
            q, k, v, g, beta, state, mask)
        after_grad = mx.grad(lambda *values: loss(recurrent.gated_delta_ops,
                                                  *values),
                             argnums=tuple(range(len(inputs))))(*inputs)
        mx.eval(after_y, after_state, *after_grad)
    finally:
        restore()
    output_diff = _max_abs(mx, before_y, after_y)
    state_diff = _max_abs(mx, before_state, after_state)
    names = ("q", "k", "v", "g", "beta") + (("state",) if initial_state else ())
    if len(before_grad) != len(after_grad) or len(before_grad) != len(names):
        raise qualify.GateError("GDN VJP omitted a required input gradient")
    grad_diff = {name: _max_abs(mx, left, right) for name, left, right in zip(
        names, before_grad, after_grad)}
    first_chunk_v_gradient = None
    first_chunk_v_gradient_diff = None
    if length > 128:
        def final_token_only(fn, *values):
            active_state = values[5] if initial_state else None
            y, _ = fn(*values[:5], active_state, mask)
            return mx.sum(y[:, -1].astype(mx.float32))

        before_last_v = mx.grad(lambda *values: final_token_only(original,
                            *values), argnums=2)(*inputs)
        restore_last, _ = patch.install()
        try:
            after_last_v = mx.grad(lambda *values: final_token_only(
                recurrent.gated_delta_ops, *values), argnums=2)(*inputs)
            mx.eval(before_last_v, after_last_v)
        finally:
            restore_last()
        first_chunk_v_gradient = float(mx.max(mx.abs(before_last_v[:, :128])).item())
        first_chunk_v_gradient_diff = _max_abs(mx, before_last_v[:, :128],
                                                after_last_v[:, :128])
        if (not math.isfinite(first_chunk_v_gradient)
                or first_chunk_v_gradient <= 0
                or first_chunk_v_gradient_diff > TOLERANCE):
            raise qualify.GateError(
                "Final-token-only GDN VJP lost earlier-chunk influence")
    if max(output_diff, state_diff, *grad_diff.values()) > TOLERANCE:
        raise qualify.GateError("GDN chunk forward/VJP parity exceeds tolerance")
    mx.clear_cache()
    return {"length": length, "masked": masked,
            "vector_gate": vector_gate, "initial_state": initial_state,
            "value_heads": value_heads, "key_heads": key_heads,
            "output_max_abs": output_diff,
            "final_state_max_abs": state_diff,
            "gradient_max_abs": grad_diff,
            "final_token_only_earlier_chunk_v_gradient_max_abs":
                first_chunk_v_gradient,
            "final_token_only_earlier_chunk_v_gradient_diff_max_abs":
                first_chunk_v_gradient_diff,
            "chunk_size": source["chunk_size_tokens"]}


def run(output: Path) -> dict:
    import mlx.core as mx
    import mlx_lm.layers.recurrent as recurrent

    qualify.host_check()
    qualify.check_foreign_workloads()
    output = qualify.within_local(output, must_exist=False)
    if (output.name != "RECEIPT.json" or output.parent.parent != ROOT.resolve(strict=False)
            or output.exists() or output.is_symlink()):
        raise qualify.GateError("GDN proof must use a fresh ignored R5 attempt")
    if importlib.metadata.version("mlx") != "0.32.5":
        raise qualify.GateError("GDN proof MLX version differs from pinned runtime")
    before = system_telemetry()
    mx.random.seed(20261212)
    rows = [one_case(*case, mx=mx, recurrent=recurrent)
            for case in CASES]
    receipt = {"schema": SCHEMA, "status": "passed",
               "mlx_version": "0.32.5", "model_calls": 0,
               "model_weights_loaded": False, "optimizer_updates": 0,
               "probe_sha256": qualify.sha256(Path(__file__)),
               "memory_telemetry_only_before": before,
               "memory_telemetry_only_after": system_telemetry(),
               "patch_sha256": qualify.sha256(Path(patch.__file__)),
               "recurrent_sha256": patch.RECURRENT_SHA256,
               "chunk_size": patch.DEFAULT_CHUNK,
               "tolerance": TOLERANCE, "cases": rows}
    output.parent.mkdir(parents=True, exist_ok=False)
    qualify.write_once(output, receipt)
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = run(args.output)
        print(json.dumps({"status": result["status"],
                          "cases": len(result["cases"]),
                          "output": str(args.output)}))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__,
                          "error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
