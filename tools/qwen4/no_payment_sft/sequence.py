"""Serial no-payment SFT. A new interpreter verifies each epoch before it can be used."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import lineage as ln
from lineage import (HOME, RUN, CHAIN, read, write, require, sha, where, verified,
                     fit, orders, corpus, qualify, fingerprint)


def epoch_rows(stage,epoch):
    key,manifest=ln.check_manifest()
    train,dev=ln.validated_rows(stage,epoch)
    order=manifest["order"][f"{stage}/{epoch}"]
    for split,batch in (("training",train),("development",dev)):
        require(fingerprint([(r["id"],r["input_ids"]) for r in batch])==order[split+"_sha256"],
                "Changed row content or order")
    return key,train,dev


def save(folder,stage,epoch,key,model,optimizer,config,probe,previous,restored,statistics_):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    model.eval()
    tensor,conf=fit.adapter.save_adapter(model,folder/"adapters",config,
                                         "Research5 no-payment supervised "+stage)
    logits=folder/"LOGIT_REFERENCE.safetensors"
    opt=folder/"optimizer.safetensors"
    mx.save_safetensors(str(logits),{"final_logits":fit.adapter.fixed_logits(model,probe["input_ids"])})
    state=tree_flatten(optimizer.state,destination={})
    updates=epoch*orders.UPDATES[stage]
    fit.shared.validate_adam_state_metadata(state,set(dict(tree_flatten(model.trainable_parameters()))),updates)
    mx.save_safetensors(str(opt),state)
    require(ln.check_manifest()[0]==key,"Manifest changed during fit")
    record=dict(stage=stage,epoch=epoch,manifest_sha256=key,optimizer_updates=updates,rank=16,
        schema=ln.OWNER,profile="rich" if stage=="rich" else stage,restored=restored,
        parent_candidate_sha256=sha(where(*previous)/"CANDIDATE.json") if previous else None,
        adapter_path=str(tensor),adapter_sha256=sha(tensor),adapter_config_sha256=sha(conf),
        optimizer_path=str(opt),optimizer_sha256=sha(opt),
        logit_reference_path=str(logits),logit_reference_sha256=sha(logits),
        model_identity_sha256=ln.game.gi.BASE_IDENTITY_SHA256,
        target_mapping_sha256=fit.baseline.TARGET_MAPPING_SHA256,lr=orders.LR,
        update_log_sha256=sha(folder/"UPDATES.jsonl"),dev_sha256=sha(folder/"DEV.json"),
        statistics=statistics_,finished_utc=qualify.utc())
    write(folder/"CANDIDATE.json",record)


def train_one(stage,epoch,folder,directory,access):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    key,train,dev=epoch_rows(stage,epoch)
    previous=ln.predecessor(stage,epoch)
    prior=verified(*previous) if previous else None
    access()
    unique={fingerprint(row["input_ids"]):row for row in train+dev}
    model,layers,config=fit.load_model(directory,list(unique.values()))
    optimizer=optim.Adam(learning_rate=orders.LR)
    restored=None
    if prior:
        old_probe=orders.development(previous[0],corpus.rows)[0]
        restored=fit.restore(model,optimizer,prior,old_probe)
        if previous[0]!=stage:
            optimizer=optim.Adam(learning_rate=orders.LR)
    offset=(epoch-1)*orders.UPDATES[stage]
    require(int(optimizer.state["step"].item())==offset,"Wrong starting step")
    write(folder/"INIT.json",dict(initial_step=offset,restored=restored,order_sha256=orders.digest(train),
                                   previous=previous,base_only=previous is None,utc=qualify.utc()))
    start={k:a+mx.zeros_like(a) for k,a in tree_flatten(model.trainable_parameters()) if k.endswith(".lora_b")}
    mx.eval(list(start.values()))
    model.train()
    undo=qualify.enable_gradient_checkpointing(layers,ple_patch=True)
    losses=[]
    began=time.monotonic()
    try:
        objective=fit.mlx_loss_full_reference if stage=="rich" else fit.adapter.full_head_loss
        gradient=nn.value_and_grad(model,objective)
        with (folder/"UPDATES.jsonl").open("x",encoding="utf8") as stream:
            for i,row in enumerate(train,1):
                access()
                t=time.monotonic()
                loss,grads=gradient(model,row["input_ids"],row["prompt_tokens"])
                mx.eval(loss,grads)
                value=float(loss.item())
                require(math.isfinite(value),"Nonfinite loss")
                fit.validate_tensors(grads,lora=True)
                access()
                optimizer.update(model,grads)
                mx.eval(model.trainable_parameters(),optimizer.state)
                fit.validate_tensors(model.trainable_parameters(),lora=True)
                fit.validate_tensors(optimizer.state)
                step=int(optimizer.state["step"].item())
                require(step==offset+i,"Wrong Adam step")
                losses.append(value)
                record=dict(row_id=row["id"],epoch=epoch,step=step,loss=value,tokens=len(row["input_ids"]),
                            seconds=time.monotonic()-t,utc=qualify.utc(),memory=qualify.mlx_memory(mx))
                print(json.dumps(record,allow_nan=False),file=stream,flush=True)
                os.fsync(stream.fileno())
                del loss,grads
                mx.clear_cache()
    finally:
        undo()
    changed={int(qualify.LAYER_RE.search(k).group(1)) for k,v in tree_flatten(model.trainable_parameters())
             if k in start and bool(mx.any(start[k]!=v).item())}
    require(changed==set(range(40)),"Missing block updates")
    elapsed=time.monotonic()-began
    scored=fit.shared.score_dev(model,dev,access)
    dev_nll=sum(x["action_nll_sum"] for x in scored)/sum(x["action_tokens"] for x in scored)
    require(math.isfinite(dev_nll) and int(optimizer.state["step"].item())==step,"DEV score/step changed")
    write(folder/"DEV.json",dict(positive_rows=scored,updates=0,action_nll=dev_nll))
    stats=dict(changed_blocks=len(changed),updates=len(losses),loss_mean=statistics.mean(losses),
               train_seconds=elapsed,dev_action_nll=dev_nll,memory=qualify.mlx_memory(mx))
    access()
    save(folder,stage,epoch,key,model,optimizer,config,dev[0],previous,restored,stats)


def verify_one(stage,epoch,folder,directory,access):
    import mlx.optimizers as optim
    _,train,dev=epoch_rows(stage,epoch)
    candidate=verified(stage,epoch,proof=False)
    path=folder/"CANDIDATE.json"
    key=sha(path)
    access()
    inference=fit.compact.fresh_reload_adapter(directory,folder/"adapters",Path(candidate["adapter_path"]),
                                               Path(candidate["logit_reference_path"]),dev[0]["input_ids"])
    access()
    model,_,_=fit.load_model(directory,[train[0],dev[0]])
    restored=fit.restore(model,optim.Adam(learning_rate=orders.LR),candidate,dev[0])
    access()
    require(sha(path)==key,"Candidate changed")
    write(folder/"VERIFIED.json",dict(candidate_sha256=key,optimizer_updates=0,training_reload=restored,
            inference_reload=inference,verified_utc=qualify.utc()))
    verified(stage,epoch)


def worker(mode,stage,epoch):
    folder=where(stage,epoch)
    previous=ln.predecessor(stage,epoch)
    if previous:
        verified(*previous)
    if mode=="train":
        folder.mkdir(mode=0o700,parents=True,exist_ok=False)
        task=train_one
    else:
        require(mode=="verify" and not (folder/"VERIFIED.json").exists(),"Already verified")
        task=verify_one
    run=folder/mode
    run.mkdir(mode=0o700,exist_ok=False)
    with ln.owner(run) as (directory,access):
        task(stage,epoch,folder,directory,access)
        access()


def plan():
    require(HOME.resolve()==HOME and not (HOME/"STOP.json").exists(),"Inactive or redirected run")
    ln.frozen()
    corpus.build()
    obj=ln.manifest()
    out=RUN/"MANIFEST.json"
    if out.exists():
        require(read(out)==obj,"Changed run plan")
    else:
        write(out,obj)
    return sha(out)


def controller():
    import fcntl
    HOME.mkdir(mode=0o700,parents=True,exist_ok=True)
    with (HOME/"sequence.lock").open("ab") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        key=plan()
        for stage,epoch in CHAIN:
            folder=where(stage,epoch)
            for mode,file in (("train","CANDIDATE.json"),("verify","VERIFIED.json")):
                if (folder/file).exists():
                    verified(stage,epoch,proof=mode=="verify")
                    continue
                require(not (folder/mode).exists() and not (HOME/"STOP.json").exists()
                        and ln.check_manifest()[0]==key,"Partial job or changed study. Preserve and review.")
                print(qualify.utc(),stage,epoch,mode,flush=True)
                subprocess.run([sys.executable,"-B","-u",str(Path(__file__).resolve()),mode,stage,str(epoch)],
                               cwd=ln.ROOT,check=True,timeout=12*3600+600)
                verified(stage,epoch,proof=mode=="verify")
        final=verified(*CHAIN[-1])
        result=dict(schema=ln.OWNER,manifest_sha256=key,verified_epochs=len(CHAIN),
                    optimizer_updates=sum(orders.UPDATES[s] for s,_ in CHAIN),prior_rl_updates=0,
                    candidate_sha256=sha(where(*CHAIN[-1])/"CANDIDATE.json"),
                    adapter_sha256=final["adapter_sha256"],verified_utc=qualify.utc())
        write(RUN/"COMPLETE.json",result)
        print(json.dumps(result),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("mode",choices=("plan","run","train","verify"))
    cli.add_argument("stage",nargs="?",choices=ln.STAGES)
    cli.add_argument("epoch",type=int,nargs="?")
    arg=cli.parse_args()
    if arg.mode=="plan":
        print(plan())
    elif arg.mode=="run":
        controller()
    else:
        worker(arg.mode,arg.stage,arg.epoch)
