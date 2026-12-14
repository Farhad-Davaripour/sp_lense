"""Diagnostic Qwen4 QSA selection capture and full-sequence teacher replay.

Use only in one isolated model process. No model patch survives the context.
The retained sparse state is ordered complete-block IDs and the final partial
block. Dense prefix visibility follows from causality. Queries use zero-based
logical positions, independent of batch padding and one-token lookahead.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import NamedTuple


def _require(condition, why):
    if not condition:
        raise ValueError(f"QSA replay: {why}")


class _Segment(NamedTuple):
    offset: object
    left: object
    right: object
    count: int
    skip: int
    keys: object
    valid: object


class _Routes(dict):
    def __init__(self, length):
        super().__init__()
        self.length = length
        self.tail = {}


def _indexers(model):
    from mlx_lm.models.qwen4_exp.layers import QSAIndexer

    layers = {i: layer.self_attn.indexer for i, layer in enumerate(model.layers)
              if layer.layer_type == "full_attention"}
    _require(layers and len({id(x) for x in layers.values()}) == len(layers)
             and all(isinstance(x, QSAIndexer) and x.token_budget > 0
                     and x.token_budget == x.block_topk * x.compress_ratio
                     for x in layers.values()), "unexpected attention layer inventory")
    return QSAIndexer, layers


@contextmanager
def _hook(cls, fn):
    original = cls.__call__
    _require(not getattr(original, "_r5_qsa_probe", False), "nested QSA probe")
    fn._r5_qsa_probe = True
    cls.__call__ = fn
    try:
        yield
    finally:
        cls.__call__ = original


@contextmanager
def capture(model, get_index):
    """Record original QSA outputs for one tracked member across changing batches.

    The caller maps its member ID to a row for each model call. A cached prefix
    that exceeds the QSA budget must itself be recorded before it is shared.
    """
    cls, layers = _indexers(model)
    by_id = {id(x): i for i, x in layers.items()}
    traces = {i: [] for i in layers}
    original = cls.__call__

    def observe(active, x, cache=None):
        row = get_index()
        if row is None:
            return original(active, x, cache)
        batch, count, _ = x.shape
        _require(type(row) is int and 0 <= row < batch, "invalid batch row")
        # update_and_fetch advances offset. Capture the old value and padding
        # before calling the indexer. Defer MLX scalar reads until finalize().
        offset = getattr(cache, "offset", 0)
        pad = getattr(cache, "left_padding", None)
        right = getattr(cache, "_right_padding", None)
        if pad is None:
            left, physical = 0, offset
        else:
            left, physical, offset = pad[row], cache._idx, offset[row]
        result = original(active, x, cache)
        # No query in these leading physical positions can require sparsity.
        skip = min(count, max(0, active.token_budget - physical))
        keys = valid = None
        if result is not None and skip < count:
            keys, valid = (a[row, skip:] for a in result)
        traces[by_id[id(active)]].append(_Segment(
            offset, left, 0 if right is None else right[row], count, skip, keys, valid))
        return result

    with _hook(cls, observe):
        yield traces


def _compact(segment, first, end, layer, blocks, tail):
    """Check complete blocks and partial tails, including all visible-key bounds."""
    import numpy as np

    budget, r = layer.token_budget, layer.compress_ratio
    start = int(segment.offset)
    left = int(segment.left)
    _require(segment.keys is not None and segment.valid is not None, "missing sparse selection")
    rows = slice(first - start - segment.skip, end - start - segment.skip)
    keys = np.asarray(segment.keys[rows], dtype=np.int32) - left
    valid = np.asarray(segment.valid[rows])
    _require(keys.shape == valid.shape == (end - first, budget + r)
             and valid.dtype == np.bool_, "unexpected QSA selection shape or type")
    q = np.arange(first, end, dtype=np.int32)[:, None]
    _require(not np.any(valid & ((keys < 0) | (keys > q))), "visible future or padding key")
    body = keys[:, :budget].reshape(end - first, layer.block_topk, r)
    ids = body[:, :, 0] // r
    n_complete = (q + 1) // r
    _require(valid[:, :budget].all() and np.all(ids < n_complete)
             and np.all(body == ids[:, :, None] * r + np.arange(r, dtype=np.int32))
             and np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0),
             "invalid or duplicate complete block")
    own = n_complete * r + np.arange(r, dtype=np.int32)
    visible = own <= q
    partial = keys[:, budget:]
    _require(np.array_equal(valid[:, budget:], visible)
             and np.array_equal(partial[visible], own[visible]), "invalid partial block")
    # Invalid positions are clipped by the original indexer to the physical
    # cache boundary. Preserve those values when possible and never expose them.
    dest = slice(first - budget, end - budget)
    blocks[dest] = ids
    tail[dest] = np.clip(partial, 0, blocks.shape[0] + budget - 1)


def finalize(model, traces, length):
    """Pack captures through P+G-1 tokens. Ignore additional lookahead queries."""
    import numpy as np

    _, layers = _indexers(model)
    _require(type(length) is int and 0 < length <= 32768, "invalid teacher length")
    _require(traces.keys() == layers.keys(), "wrong attention layer set")
    routes = _Routes(length)
    for index, layer in layers.items():
        budget = layer.token_budget
        sparse = max(0, length - budget)
        blocks = np.empty((sparse, layer.block_topk), dtype=np.uint16)
        tail = np.empty((sparse, layer.compress_ratio), dtype=np.uint16)
        cursor = previous_right = 0
        for segment in traces[index]:
            if cursor >= length and not previous_right:
                break
            start, left = int(segment.offset), int(segment.left)
            _require(left >= 0 and start + left >= 0, "invalid padding")
            # BatchKVCache.finalize moves padded prefill rows to the left.
            # Real decoding resumes at the first logical position they occupied.
            if previous_right and start == cursor - previous_right:
                cursor = start
            # A missing prefix is reconstructible only while fully causal.
            if not cursor and 0 <= start <= budget:
                cursor = start
            _require(max(0, start) == cursor, "missing or overlapping queries")
            end = start + segment.count
            first = max(start, budget)
            if first < min(end, length):
                _compact(segment, first, min(end, length), layer, blocks, tail)
            cursor = max(0, end)
            previous_right = int(segment.right)
        _require(cursor - previous_right >= length, "incomplete layer trace")
        blocks.setflags(write=False)
        tail.setflags(write=False)
        routes[index] = blocks
        routes.tail[index] = tail
    return routes


@contextmanager
def replay(model, routes):
    """Apply the recorded mask to the single-sequence, uncached training path."""
    import mlx.core as mx

    cls, layers = _indexers(model)
    by_id = {id(x): i for i, x in layers.items()}
    length = routes.length
    _require(routes.keys() == routes.tail.keys() == layers.keys(), "incompatible route set")
    packed = {}
    for i, layer in layers.items():
        n = max(length - layer.token_budget, 0)
        _require(routes[i].shape == (n, layer.block_topk)
                 and routes.tail[i].shape == (n, layer.compress_ratio), "changed route shape")
        if n:
            packed[i] = (mx.array(routes[i], dtype=mx.int32),
                         mx.array(routes.tail[i], dtype=mx.int32))

    def select(active, x, cache=None):
        _require(cache is None and x.shape[:2] == (1, length) and active.training,
                 "expected uncached [1, length] training input")
        budget, r = active.token_budget, active.compress_ratio
        if length <= budget:
            return None
        # The training path converts these to a dense bool mask. Prefix slots
        # may be ordered causally since each of their visible keys is retained.
        ids, tail = packed[by_id[id(active)]]
        body = (ids[:, :, None] * r + mx.arange(r)).reshape(length - budget, budget)
        prefix = mx.broadcast_to(mx.arange(budget + r)[None, :], (budget, budget + r))
        tok = mx.concatenate([mx.minimum(prefix, length - 1),
                              mx.concatenate([body, tail], axis=1)], axis=0)
        # Build validity before clipping. An out-of-range tail can otherwise
        # alias the final visible token on a one-token decode.
        q = mx.arange(length)[:, None]
        partial = ((q[budget:] + 1) // r) * r + mx.arange(r)
        valid = mx.concatenate([prefix <= q[:budget],
            mx.concatenate([mx.ones(body.shape, dtype=mx.bool_), partial <= q[budget:]], axis=1)], axis=0)
        return mx.stop_gradient(tok[None]), mx.stop_gradient(valid[None])

    with _hook(cls, select):
        yield
