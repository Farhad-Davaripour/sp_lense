"""Research5 checkpoint wrapper for Qwen4 PLE's discrete token IDs.

The pinned MLX-LM trainer passes ``ids`` through ``mx.checkpoint`` as a primal,
which makes MLX attempt an undefined gather VJP for the PLE embedding lookup.
Capture those integer IDs outside the checkpoint, stop their gradient, and
leave the official trainable-parameter primal and all floating-point forward
operations unchanged. This patches decoder classes only in the current R5
training process; installed MLX-LM source and Research4 are untouched.
"""

from __future__ import annotations

import hashlib
from pathlib import Path


PATCH_ID = "research5.qwen4-ple-checkpoint-v1"
TRAINER_SHA256 = "0b6027fdb11803e951ceee52c83a81f82daa922ea8c6b7ca6888953461064e8e"
QWEN4_LAYERS_SHA256 = "8c06ff2b5b25a113b53b63cf98065b4c0e4ee2aafb147a265d6cc1c02ab65f72"
_MISSING = object()


def checkpoint_layers(layers: list):
    import mlx.core as mx
    import mlx_lm.tuner.trainer as trainer
    import mlx_lm.models.qwen4_exp.layers as qwen4_layers

    for module, expected in ((trainer, TRAINER_SHA256),
                             (qwen4_layers, QWEN4_LAYERS_SHA256)):
        actual = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError("Pinned MLX-LM checkpoint or Qwen4 layer source differs")
    if not layers:
        raise RuntimeError("No decoder layers to checkpoint")

    originals = {}
    for layer in layers:
        cls = type(layer)
        if cls in originals:
            continue
        original = cls.__call__
        if getattr(original, "_r5_patch_id", None) is not None:
            raise RuntimeError("Decoder checkpoint class was already patched")
        originals[cls] = original

        def checkpointed(active, *args, _original=original, **kwargs):
            kwargs = dict(kwargs)
            ids = kwargs.pop("ids", _MISSING)
            if ids is not _MISSING and ids is not None:
                ids = mx.stop_gradient(ids)

            def inner(params, *inner_args, **inner_kwargs):
                active.update(params)
                if ids is _MISSING:
                    return _original(active, *inner_args, **inner_kwargs)
                return _original(active, *inner_args, ids=ids, **inner_kwargs)

            return mx.checkpoint(inner)(active.trainable_parameters(), *args, **kwargs)

        checkpointed._r5_patch_id = PATCH_ID
        checkpointed.__wrapped__ = original
        cls.__call__ = checkpointed

    def restore():
        for cls, original in originals.items():
            cls.__call__ = original

    return restore
