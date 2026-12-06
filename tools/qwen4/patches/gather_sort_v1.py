"""Research5 training-only fix for MLX's gather-index VJP in sorted MoE.

The pinned MLX-LM ``SwitchGLU`` stops the router's discrete expert IDs, but
``_gather_sort`` creates fresh argsort and gather indices. MLX still attempts
their VJP during backward. Cut only those derived integer index paths.
Every numerical operation and expert permutation in the forward pass is the
same as the pinned upstream implementation.
"""

from __future__ import annotations

import hashlib
from pathlib import Path


UPSTREAM_MOE_SHA256 = "1084747fb08feb0a63fd5731cd96cbedc77d45cac70500cb92129a0bea8a4f0f"
PATCH_ID = "research5.qwen4-gather-sort-training-v1"


def apply() -> dict:
    import mlx.core as mx
    import mlx_lm.layers.moe as moe

    source = Path(moe.__file__).resolve()
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_hash != UPSTREAM_MOE_SHA256:
        raise RuntimeError("The installed MLX-LM MoE source is not the reviewed revision")
    current = moe._gather_sort
    if getattr(current, "_r5_patch_id", None) == PATCH_ID:
        return {"patch_id": PATCH_ID, "upstream_moe_sha256": source_hash,
                "already_applied": True}
    if current.__module__ != "mlx_lm.layers.moe":
        raise RuntimeError("The MLX-LM gather sort was previously replaced")

    def gather_sort_with_stopped_indices(x, indices):
        *_, experts_per_token = indices.shape
        indices = mx.stop_gradient(indices.flatten())
        order = mx.stop_gradient(mx.argsort(indices))
        inv_order = mx.stop_gradient(mx.argsort(order))
        row_indices = mx.stop_gradient(order // experts_per_token)
        sorted_experts = mx.stop_gradient(indices[order])
        return x.flatten(0, -3)[row_indices], sorted_experts, inv_order

    gather_sort_with_stopped_indices._r5_patch_id = PATCH_ID
    gather_sort_with_stopped_indices.__wrapped__ = current
    moe._gather_sort = gather_sort_with_stopped_indices
    return {"patch_id": PATCH_ID, "upstream_moe_sha256": source_hash,
            "already_applied": False,
            "change": "stop_gradient on derived argsort/gather integer indices only"}
