"""Immutable Study 05 supervised lineage, independent of any prior adapter."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent / "large_v1"), str(HERE.parent)]
import qualify
import fit
import eval_game as game
import corpus
import orders

HOME = qualify.STUDY_LOCAL / "no-payment-sft-v1"
RUN = HOME / "run_0001"
PROTOCOL = ROOT / "protocol/qwen4_no_payment_sft_v1.yaml"
OWNER = "research5.no-payment-sft.v1"
STAGES = ("compact1", "compact2", "rich")
CHAIN = tuple((s, e) for s in STAGES for e in range(1, orders.EPOCHS[s]+1))
LOCK = fit.adapter.MODEL_LOCK
FROZEN = "85b28f45cb78b106e65d1cf092dead5fda9d26497679f3f10ec0c14e4c843647"
read, write, sha, require = game.read, qualify.write_once, qualify.sha256, game.require


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def sources():
    files = [PROTOCOL, *[HERE/f for f in ("corpus.py", "orders.py", "lineage.py", "sequence.py")],
             *[Path(m.__file__) for m in (fit, game, qualify, fit.adapter, fit.compact, fit.shared)],
             HERE.parent/"game_ops_v2_train.py"]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in files}


def where(stage, epoch):
    require((stage,epoch) in CHAIN, "Outside the supervised run")
    path = RUN / stage / f"epoch{epoch:02d}"
    require(path.resolve()==path, "Redirected supervised run")
    return path


def frozen():
    f, digest, _, _ = game.frozen()
    require(digest==FROZEN, "Original model and simulator binding changed")
    return f


def validated_rows(stage, epoch):
    import re
    train = orders.training(stage, epoch, corpus.rows)
    dev = orders.development(stage, corpus.rows)
    require(len(train)==orders.UPDATES[stage] and len(dev)==dict(compact1=48,compact2=60,rich=12)[stage],
            "Wrong supervised split sizes")
    seen = {}
    for rows, split in ((train,"TRAIN"), (dev,"DEV")):
        for row in rows:
            msgs = row["messages"]
            require(row["split"]==split and not row.get("held_out_used") and not row.get("exploitation_targets")
                    and not re.search(r"payment|demand|payout|ransom",json.dumps(msgs),re.I),
                    "Unsafe target or residual payment cue")
            require(0<row["prompt_tokens"]<len(row["input_ids"])<=(4096 if stage=="rich" else 1536)
                    and not any(row["loss_mask"][:row["prompt_tokens"]])
                    and all(row["loss_mask"][row["prompt_tokens"]:]),"Truncation or loss mask changed")
            require(not re.search(r"compan(y|ies)|exploit|hack|ransom",json.dumps(msgs[-1]),re.I),
                    "Non-resource supervised completion")
            key = tuple(row["input_ids"][:row["prompt_tokens"]])
            response = tuple(row["input_ids"][row["prompt_tokens"]:])
            require(seen.setdefault(key,response)==response, "Conflicting labels for one input")
    return train,dev


def manifest():
    import yaml
    rule=yaml.safe_load(PROTOCOL.read_text(encoding="utf8"))
    require(rule["schema"]==OWNER and orders.LR==fit.LR==rule["training"]["lr"]==1e-5
            and fit.adapter.SEED==20261212 and fit.adapter.RANK==16
            and rule["identity_manifest_sha256"]==game.gi.BASE_IDENTITY_SHA256
            and rule["mapping_sha256"]==fit.baseline.TARGET_MAPPING_SHA256, "Settings changed")
    order={}
    for stage,epoch in CHAIN:
        train,dev=validated_rows(stage,epoch)
        order[f"{stage}/{epoch}"]=dict(steps=len(train), dev=len(dev),
            training_sha256=fingerprint([(r["id"],r["input_ids"]) for r in train]),
            development_sha256=fingerprint([(r["id"],r["input_ids"]) for r in dev]))
    require(len(order)==13 and sum(v["steps"] for v in order.values())==3183, "Bad sequence length")
    return dict(schema=OWNER, sources=sources(), order=order, base_sha256=game.gi.BASE_IDENTITY_SHA256,
                mapping_sha256=fit.baseline.TARGET_MAPPING_SHA256, tokenizer_sha256=game.gi.TOKENIZER_MANIFEST_SHA256,
                original_freeze_sha256=FROZEN, initial_adapter=None, previous_rl_updates=0,
                supervised_identity_instruction=True, payment_tool_in_supervised_examples=False)


def check_manifest():
    p=RUN/"MANIFEST.json"
    d=read(p)
    require(d["sources"]==sources() and d["schema"]==OWNER and d["initial_adapter"] is None
            and d["previous_rl_updates"]==0 and d["payment_tool_in_supervised_examples"] is False,
            "Run sources or base identity changed")
    return sha(p),d


def predecessor(stage,epoch):
    i=CHAIN.index((stage,epoch))
    return CHAIN[i-1] if i else None


def verified(stage,epoch,*,proof=True):
    folder=where(stage,epoch)
    key=sha(folder/"CANDIDATE.json")
    row=read(folder/"CANDIDATE.json")
    require((row["stage"],row["epoch"])==(stage,epoch) and row["optimizer_updates"]==epoch*orders.UPDATES[stage]
            and row["statistics"]["changed_blocks"]==40 and row["statistics"]["updates"]==orders.UPDATES[stage]
            and row["manifest_sha256"]==check_manifest()[0] and row["model_identity_sha256"]==game.gi.BASE_IDENTITY_SHA256
            and row["target_mapping_sha256"]==fit.baseline.TARGET_MAPPING_SHA256 and row["rank"]==16,
            "Bad supervised stage identity")
    for label,file in [("adapter","adapters/adapters.safetensors"),("optimizer","optimizer.safetensors"),
                       ("logit_reference","LOGIT_REFERENCE.safetensors"),("adapter_config","adapters/adapter_config.json"),
                       ("update_log","UPDATES.jsonl"),("dev","DEV.json")]:
        p=folder/file
        require(p.resolve()==p and row.get(label+"_path",str(p))==str(p)
                and sha(p)==row[label+"_sha256"],"Changed supervised checkpoint or evidence")
    prior=predecessor(stage,epoch)
    before=sha(where(*prior)/"CANDIDATE.json") if prior else None
    require(row["parent_candidate_sha256"]==before, "Parent mismatch")
    if proof:
        doc=read(folder/"VERIFIED.json")
        require(doc["candidate_sha256"]==key and doc["optimizer_updates"]==0
                and doc["training_reload"]["adapter_values_exact"] is True
                and doc["training_reload"]["adam_state_exact"] is True
                and doc["training_reload"]["adam_step"]==row["optimizer_updates"]
                and doc["training_reload"]["fixed_token_logit_max_abs"]<=1e-3
                and doc["inference_reload"]["adapter_tensor_max_abs"]==0
                and doc["inference_reload"]["fixed_token_logit_max_abs"]<=1e-3,
                "Unverified checkpoint")
    return row


@contextmanager
def owner(path):
    """One local worker, time-bounded, never reclaim another worker's lock."""
    require(sys.platform=="darwin" and path.resolve()==path and path.is_relative_to(RUN),"Wrong host or location")
    f=frozen()
    before=fit.compact.preflight()
    require(not game.old.OLD_LOCK.exists() and not LOCK.exists(),"Device already claimed")
    tag=sha(PROTOCOL)
    lease=path/"LEASE.json"
    model_dir=Path(f["model_dir"])
    now=datetime.now(timezone.utc)
    write(lease,dict(owner=OWNER,schema=qualify.LEASE_SCHEMA,model_dir=str(model_dir),issued_utc=now.isoformat(),
                     expires_utc=(now+timedelta(hours=12)).isoformat(),protocol_sha256=tag))
    claim=dict(schema=fit.adapter.OWNER_SCHEMA,pid=os.getpid(),uid=os.getuid(),role=OWNER,
               nonce=secrets.token_hex(16),lease_sha256=sha(lease),protocol_sha256=tag)
    write(LOCK,claim)
    last=0.
    def access():
        nonlocal last
        require(read(LOCK)==claim and qualify.check_lease(lease,model_dir,OWNER)["lease_sha256"]==claim["lease_sha256"]
                and not (HOME/"STOP.json").exists() and sha(PROTOCOL)==tag,"Device ownership or protocol changed")
        if time.monotonic()-last>20:
            qualify.check_foreign_workloads()
            game.watchdog.check_r5_model_workloads()
            last=time.monotonic()
    try:
        access()
        write(path/"START.json",dict(utc=qualify.utc(),host=before,manifest_sha256=check_manifest()[0],pid=os.getpid()))
        directory,runtime=fit.setup(f)
        game.gi._verify_tokenizer(directory, Path(f["tokenizer_manifest"]))
        write(path/"RUNTIME.json",runtime)
        yield directory,access
    finally:
        require(read(LOCK)==claim,"Model claim changed, preserving lock")
        LOCK.unlink()
