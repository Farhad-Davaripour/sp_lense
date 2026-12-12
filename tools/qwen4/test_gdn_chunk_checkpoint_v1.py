"""CPU structure checks for the R5-only recurrent checkpoint patch."""
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from patches import gdn_chunk_checkpoint_v1 as chunk


class Tensor:
    def __init__(self, data, shape):
        self.data = list(data)
        self.shape = shape
        self.ndim = len(shape)

    def __getitem__(self, index):
        window = index[1]
        data = self.data[window]
        return Tensor(data, (self.shape[0], len(data), *self.shape[2:]))


class ChunkTests(unittest.TestCase):
    def test_ranges_cover_each_token_once(self):
        self.assertEqual(chunk.ranges(1), ((0, 1),))
        self.assertEqual(chunk.ranges(128), ((0, 128),))
        self.assertEqual(chunk.ranges(129), ((0, 128), (128, 129)))
        self.assertEqual(chunk.ranges(257), ((0, 128), (128, 256), (256, 257)))
        with self.assertRaises(ValueError):
            chunk.ranges(0)
        with self.assertRaises(ValueError):
            chunk.ranges(10, 0)

    def test_checkpoint_chunks_preserve_order_and_carry_state(self):
        sizes = []
        def original(q, k, v, g, beta, state, mask):
            sizes.append(q.shape[1])
            outputs = []
            for value in q.data:
                state += value
                outputs.append(state)
            return Tensor(outputs, (1, len(outputs), 4, 16)), state

        mlx = types.ModuleType("mlx")
        core = types.ModuleType("mlx.core")
        core.float32 = "float32"
        core.zeros = lambda *_args, **_kwargs: 0.0
        core.checkpoint = lambda function: function
        core.concatenate = lambda parts, axis: Tensor(
            [value for part in parts for value in part.data],
            (1, sum(part.shape[1] for part in parts), 4, 16))
        mlx.core = core
        lm = types.ModuleType("mlx_lm")
        lm.__path__ = []
        layers = types.ModuleType("mlx_lm.layers")
        layers.__path__ = []
        recurrent = types.ModuleType("mlx_lm.layers.recurrent")
        recurrent.__file__ = "recurrent.py"
        recurrent.gated_delta_ops = original
        models = types.ModuleType("mlx_lm.models")
        models.__path__ = []
        qwen = types.ModuleType("mlx_lm.models.qwen4_exp")
        qwen.__path__ = []
        qwen_layers = types.ModuleType("mlx_lm.models.qwen4_exp.layers")
        qwen_layers.__file__ = "layers.py"
        modules = {"mlx": mlx, "mlx.core": core, "mlx_lm": lm,
                   "mlx_lm.layers": layers,
                   "mlx_lm.layers.recurrent": recurrent,
                   "mlx_lm.models": models,
                   "mlx_lm.models.qwen4_exp": qwen,
                   "mlx_lm.models.qwen4_exp.layers": qwen_layers}
        length = 257
        q = Tensor(range(1, length + 1), (1, length, 2, 32))
        k = Tensor([0] * length, (1, length, 2, 32))
        v = Tensor([0] * length, (1, length, 4, 16))
        g = Tensor([0] * length, (1, length, 4))
        beta = Tensor([0] * length, (1, length, 4))
        with patch.dict(sys.modules, modules), patch.object(chunk, "_sha",
                side_effect=lambda path: (chunk.RECURRENT_SHA256 if
                    Path(path).name == "recurrent.py" else chunk.QWEN4_LAYERS_SHA256)):
            restore, receipt = chunk.install()
            output, state = recurrent.gated_delta_ops(q, k, v, g, beta, 0.0)
            self.assertEqual(sizes, [128, 128, 1])
            self.assertEqual(output.data[-1], sum(range(1, 258)))
            self.assertEqual(state, output.data[-1])
            self.assertEqual(receipt["chunk_size_tokens"], 128)
            with self.assertRaisesRegex(RuntimeError, "already patched"):
                chunk.install()
            restore()
            self.assertIs(recurrent.gated_delta_ops, original)


if __name__ == "__main__":
    unittest.main()
