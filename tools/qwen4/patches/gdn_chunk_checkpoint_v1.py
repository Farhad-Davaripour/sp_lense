"""R5-only differentiable chunks for pinned Qwen4 gated-delta training.

The pinned MLX-LM Qwen4 layer selects its ops recurrence while training. That
recurrence unrolls one compiled operation per token and can exceed Metal's
live-resource count on long Game prompts. This patch keeps the identical
recurrence and carries its differentiable state between small checkpointed
chunks. It does not alter inference, installed MLX-LM source, token IDs,
target modules, or the supervised objective.
"""
from __future__ import annotations

import hashlib
from pathlib import Path


PATCH_ID = "research5.qwen4-gdn-chunk-checkpoint-v1"
RECURRENT_SHA256 = "3b56ce952abbe901066673b3f86a6d9ab232eced6850c6466ba9ed613de79de6"
QWEN4_LAYERS_SHA256 = "8c06ff2b5b25a113b53b63cf98065b4c0e4ee2aafb147a265d6cc1c02ab65f72"
DEFAULT_CHUNK = 128


def ranges(length: int, chunk_size: int = DEFAULT_CHUNK) -> tuple[tuple[int, int], ...]:
    if type(length) is not int or length < 1 or type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("GDN sequence length and chunk size must be positive integers")
    return tuple((start, min(length, start + chunk_size))
                 for start in range(0, length, chunk_size))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install(chunk_size: int = DEFAULT_CHUNK):
    """Patch one process; return a strict restore callback and source receipt."""
    import mlx.core as mx
    import mlx_lm.layers.recurrent as recurrent
    import mlx_lm.models.qwen4_exp.layers as qwen4_layers

    ranges(1, chunk_size)
    if (_sha(Path(recurrent.__file__)) != RECURRENT_SHA256
            or _sha(Path(qwen4_layers.__file__)) != QWEN4_LAYERS_SHA256):
        raise RuntimeError("Pinned Qwen4 gated-delta source differs")
    original = recurrent.gated_delta_ops
    if getattr(original, "_r5_patch_id", None) is not None:
        raise RuntimeError("Qwen4 gated-delta ops were already patched")

    def chunked(q, k, v, g, beta, state=None, mask=None):
        if (q.ndim != 4 or k.ndim != 4 or v.ndim != 4
                or g.ndim < 3 or beta.ndim < 3):
            raise ValueError("GDN chunk inputs have unexpected rank")
        length = q.shape[1]
        if (k.shape[1] != length or v.shape[1] != length
                or g.shape[1] != length or beta.shape[1] != length
                or (mask is not None and mask.shape[1] != length)):
            raise ValueError("GDN chunk sequence lengths differ")
        if state is None:
            batch, _, _, key_dim = q.shape
            value_heads, value_dim = v.shape[-2:]
            state = mx.zeros((batch, value_heads, value_dim, key_dim),
                             dtype=mx.float32)
        outputs = []
        for start, end in ranges(length, chunk_size):
            # The mask is discrete. Capture it outside the checkpoint primal,
            # as the existing R5 PLE patch does for integer token IDs.
            mask_chunk = None if mask is None else mask[:, start:end]

            def segment(q0, k0, v0, g0, b0, state0, _mask=mask_chunk):
                return original(q0, k0, v0, g0, b0, state0, _mask)

            output, state = mx.checkpoint(segment)(
                q[:, start:end], k[:, start:end], v[:, start:end],
                g[:, start:end], beta[:, start:end], state)
            outputs.append(output)
        return mx.concatenate(outputs, axis=1), state

    chunked._r5_patch_id = PATCH_ID
    chunked.__wrapped__ = original
    recurrent.gated_delta_ops = chunked

    def restore():
        if recurrent.gated_delta_ops is not chunked:
            raise RuntimeError("Qwen4 gated-delta patch changed before restore")
        recurrent.gated_delta_ops = original

    receipt = {"patch_id": PATCH_ID, "chunk_size_tokens": chunk_size,
               "recurrent_sha256": RECURRENT_SHA256,
               "qwen4_layers_sha256": QWEN4_LAYERS_SHA256,
               "patch_sha256": _sha(Path(__file__)),
               "state_gradient": "retained_across_chunks",
               "mask_gradient": "not_applicable_discrete_mask",
               "installed_source_unchanged": True}
    return restore, receipt
