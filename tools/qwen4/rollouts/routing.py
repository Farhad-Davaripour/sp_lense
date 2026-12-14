"""Training-only exact batch reconstruction and replay of discrete Qwen4 choices.

Record the sampled expert IDs and sparse keys without retaining hidden vectors.
Recompute gates, expert outputs and attention scores with gradients. Never force
choices for candidate evaluation, public playback or future gameplay.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import sys

from common import HERE, RUN, digest, require, sha
sys.path.insert(0,str(HERE.parent/"rollout_research"))
from batch_route_probe import tracking
import precision_probe
import qsa_probe
import route_probe
from parallel import generate_many


def widen(model):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    trainable = {k:a for k,a in tree_flatten(model.parameters())
                 if k.endswith((".lora_a",".lora_b"))}
    require(len(trainable)==620 and all(a.dtype==mx.float32 for a in trainable.values()),
            "Unexpected adapter representation")
    precision_probe.widen(model,"all")
    fresh = dict(tree_flatten(model.parameters()))
    require(all(fresh[k] is a for k,a in trainable.items()), "Widening changed the adapter")


def key(turn):
    return digest([turn["prompt_ids"],turn["generated_token_ids"],turn["logprobs"]])


def record_one(engine, requests, recorded, target, path):
    """Recreate the exact active slots of a previous turn before unloading the policy."""
    import numpy as np
    require(path.resolve()==path and path.is_relative_to(RUN) and path.suffix==".npz",
            "Route destination outside private data")
    require(len(requests)==len(recorded) and 0<=target<len(requests)<=16,"Invalid target")
    row=recorded[target]
    engine.access()
    length=len(row["prompt_ids"])+len(row["generated_token_ids"])-1
    require(row["status"]=="action" and length<engine.cfg["max_train_tokens"], "Invalid route length")
    base = engine.prefix, engine.cache
    try:
        with tracking(target) as focus, route_probe.capture(engine.model,focus) as trace, \
                qsa_probe.capture(engine.model,focus) as qs:
            if row["metrics"]["shared_tokens"] == engine.cfg["prefix"]:
                engine.prepare(engine.cfg["prefix"])
            # A miss in this slot does not invalidate another slot's prefix.
            # Identical prompts build their shared state inside generate_many.
            recovered=generate_many(engine,requests,prefill_batch=1,deferred=engine.cfg["deferred"])
    finally:
        engine.prefix,engine.cache=base
    require(all(key(a)==key(b) and a["metrics"]["shared_tokens"]==b["metrics"]["shared_tokens"]
                for a,b in zip(recovered,recorded,strict=True)), "Regenerated batch differs from collection")
    mx=engine.mx
    expert=[]
    for layer in route_probe.blocks(engine.model):
        indices=mx.concatenate(trace[id(layer.switch_mlp)],axis=1)
        require(indices.shape in ((1,length,8),(1,length+1,8)),"Incomplete routing trace")
        expert.append(indices[0,:length])
    choices = np.asarray(mx.stack(expert))
    require(choices.shape==(40,length,8) and choices.min()>=0 and choices.max()<256
            and (np.diff(np.sort(choices.astype(np.int32),axis=-1),axis=-1)>0).all(), "Bad MoE routes")
    sparse = qsa_probe.finalize(engine.model,qs,length)
    arrays = {"expert":choices.astype(np.uint8), "turn":np.array(key(row)),
              "batch":np.array(digest([key(x) for x in recorded]))}
    for index in sparse:
        arrays[f"blocks_{index}"]=sparse[index]
        arrays[f"tail_{index}"]=sparse.tail[index]
    engine.access()
    with path.open("xb") as f:
        np.savez(f,**arrays)
        f.flush()
        os.fsync(f.fileno())


@contextmanager
def replay(model,turn):
    """Restore only a preflight-bound, single turn. Re-entrant checkpoint calls use layer IDs."""
    import mlx.core as mx
    import numpy as np
    receipt=turn["_routing"]
    path=Path(receipt["path"])
    require(path.resolve()==path and path.is_relative_to(RUN) and path.suffix==".npz"
            and sha(path)==receipt["sha256"], "Route file changed")
    length=len(turn["prompt_ids"])+len(turn["generated_token_ids"])-1
    with np.load(path,allow_pickle=False) as data:
        require(str(data["turn"])==key(turn),"Route bound to another sample")
        expert=data["expert"]
        require(expert.dtype==np.uint8 and expert.shape==(40,length,8)
                and (np.diff(np.sort(expert.astype(np.int32),axis=-1),axis=-1)>0).all(),
                "Invalid expert selection")
        routes=[mx.array(row[None],dtype=mx.uint32) for row in expert]
        sparse=qsa_probe._Routes(length)
        _,layers=qsa_probe._indexers(model)
        for i,layer in layers.items():
            blocks,tail=data[f"blocks_{i}"],data[f"tail_{i}"]
            require(blocks.dtype==np.uint16 and tail.dtype==np.uint16,"Wrong block types")
            require(blocks.shape==(max(0,length-layer.token_budget),layer.block_topk) and
                    tail.shape==(len(blocks),layer.compress_ratio),"Invalid sparse route size")
            if len(blocks):
                q=np.arange(layer.token_budget,length)[:,None]
                n=(q+1)//layer.compress_ratio
                own=n*layer.compress_ratio+np.arange(layer.compress_ratio)
                valid=own<=q
                require((tail<length).all() and np.array_equal(own[valid],tail[valid]),
                        "Invalid sparse tail")
                require((blocks<n).all() and (np.diff(np.sort(blocks.astype(np.int32),axis=1),axis=1)>0).all(),
                        "Repeat or future key block")
            sparse[i],sparse.tail[i]=blocks,tail
    with route_probe.replay(model,routes), qsa_probe.replay(model,sparse):
        yield
