"""Verified immutable policies, daily pins and atomic switches on the private Mini."""
from datetime import date, datetime, timezone
import json
import math
import os
from pathlib import Path
import tempfile

import common as c
from common import digest, read, require, sha, write


def seed():
    return dict(kind="seed", day=None, adapter_sha256=c.ADAPTER,
                candidate_sha256=c.ADAPTER_MANIFEST,decision_sha256=None)


def check_day(day):
    require(date.fromisoformat(day).isoformat()==day, "Invalid work date")
    return day


def base():
    root=c.RUN/"policy"
    require(root.resolve()==root,"Policy storage redirected")
    return root


def pointer():
    path=base()/"ACTIVE.json"
    if not os.path.lexists(path):
        require(not (base()/"INITIALIZED.json").exists(),"Lost active pointer")
        return dict(generation=0,current=seed(),previous=None,operation="initial")
    value=read(path)
    require(value["generation"]>=0 and value["current"].get("kind") in ("seed","promoted"),
            "Invalid active pointer")
    if value["generation"]==0:
        require(value==dict(generation=0,current=seed(),previous=None,operation="initial"),
                "Initial policy changed")
    else:
        evidence=base()/"changes"/(value["change_id"]+".json")
        require(evidence.resolve().parent==base()/"changes" and sha(evidence)==value["change_sha256"],
                "Active switch evidence changed")
        require(read(evidence)["next"]=={k:v for k,v in value.items() if k!="change_sha256"},
                "Altered active state")
    return value


def initialize():
    p=base()/"ACTIVE.json"
    if not p.exists():
        write(p,pointer())
    marker=base()/"INITIALIZED.json"
    if not marker.exists():
        write(marker,dict(seed=seed(),date=datetime.now(timezone.utc).isoformat()))
    require(read(marker)["seed"]==seed(),"Study origin changed")
    return pointer()


def for_day(day, revision):
    p=base()/"pins"/(check_day(day)+".json")
    if os.path.lexists(p):
        row=read(p)
        require(row["day"]==day and row["runtime"]==revision,"Pinned work date changed")
        return row["actor"]
    return pointer()["current"]


def pin_day(cfg, *, allow_create):
    day=check_day(cfg["day"])
    path=base()/"pins"/(day+".json")
    require(not cfg["diagnostic"] and cfg==c.cfg_for_day(day),"Wrong policy settings")
    actor=cfg["active_checkpoint"]
    require(actor["day"] is None or actor["day"]<day,"Checkpoint from future day")
    expected=dict(day=day,actor=actor,runtime=c.runtime_id(),policy_id=cfg["policy_id"])
    if not os.path.lexists(path):
        require(allow_create and initialize()["current"]==actor, "Missing or stale day pin")
        write(path,expected)
    require(read(path)==expected and pointer()["current"]==actor,"Cannot mix actors during a day")


def _artifact(path, expected):
    require(path.resolve()==path and path.is_file() and sha(path)==expected,
            f"Invalid candidate evidence {path.name}")


def candidate(day, parent=None):
    """Verify the original scheduled job, reload, training provenance and every artifact."""
    check_day(day)
    root=c.RUN/"days"/day
    folder=root/"candidate"
    require(folder.resolve()==folder and root.resolve()==root,"Candidate folder redirected")
    manifest=folder/"CANDIDATE.json"
    row=read(manifest)
    key=sha(manifest)
    reload=read(folder/"RELOAD_VERIFIED.json")
    proof=reload["inference_reload"]
    ident=row["identity"]
    settings=ident["settings"]
    cfg=read(root/"jobs/train/START.json")["config"]
    if day>=c.CUTOVER:
        import neutral
        import trainer
        require(all(settings.get(k)==cfg.get(k)==v for k,v in (
                    ("prompt_condition","neutral"),("system_sha256",neutral.SYSTEM_SHA),
                    ("task_sha256",neutral.TASK_SHA)))
                and ident.get("legacy_prompted_probe_used") is False
                and ident.get("technical_probe")==trainer.technical_probe(),
                "Only neutral collection and training inputs qualify after the cutoff")
    else:
        require(day==c.LAST_LEGACY_DAY and key=="e95aa786711081c2da753e8889cd27a27604ba40e9ebdfdcac69eee276ee260b",
                "Unapproved historical adapter")
    require(cfg["day"]==settings["day"]==day and cfg["diagnostic"] is settings["diagnostic"] is False
            and settings["adapter_sha256"]==ident["reference_adapter_sha256"]==cfg["adapter_sha256"]
            and settings["policy_id"]==cfg["policy_id"]
            and settings["protocol_sha256"]==cfg["protocol_sha256"]
            and settings["arithmetic"]==cfg["arithmetic"]=="wide_replay"
            and ident["freeze_sha256"]==c.FROZEN_SHA and row["schema"]=="research5.qwen4-rollout.grpo-candidate.v1"
            and row["status"]=="candidate" and row["optimizer_updates"]==1
            and row["statistics"]["changed_blocks"]==40 and math.isfinite(row["statistics"]["candidate_kl"])
            and row["automatic_promotion"] is reload["automatic_promotion"] is False
            and reload["status"]=="verified" and reload["optimizer_updates"]==0
            and reload["candidate_sha256"]==key and reload["adapter_sha256"]==row["adapter_sha256"]
            and reload["adam_state_exact"] is reload["adapter_values_exact"] is True
            and reload["adam_step"]==1 and proof["lora_arrays"]==620
            and proof["adapter_tensor_max_abs"]==0 and 0<=proof["fixed_token_logit_max_abs"]<=1e-3
            and proof["forced_routes"] is False and proof["optimizer_updates_after_reload"]==0,
            "Candidate lacks an exact non-diagnostic reload")
    if parent is not None:
        require(ident["parent_sha256"]==parent["candidate_sha256"]
                and ident["reference_adapter_sha256"]==parent["adapter_sha256"]
                and cfg.get("active_checkpoint",seed())==parent,"Candidate trained from another parent")
    for field,name in (("adapter","adapters/adapters.safetensors"),("adapter_config","adapters/adapter_config.json"),
                       ("optimizer","optimizer.safetensors"),("logit_reference","LOGIT_REFERENCE.safetensors"),
                       ("started","START.json"),("micro","MICRO.jsonl"),("parity","PARITY.json")):
        _artifact(folder/name,row[field+"_sha256"])
    parity=read(folder/"PARITY.json")
    _artifact(folder/"PARITY.jsonl",parity["draws_sha256"])
    training=read(folder/"START.json")
    sealed=read(root/"SEALED.json")
    require(parity["passed"] is True and parity["failed"]==0 and
            parity["checked"]==training["draw_count"]==row["statistics"]["microbatches"]>0
            and training["identity"]==ident and sealed["diagnostic"] is False
            and sealed["config_sha256"]==digest(cfg) and sealed["policy_id"]==settings["policy_id"]
            and training["batch_sha256"]==digest(sealed["selected"]),"Batch or numerical audit changed")
    for stage, status in [("train","trained"),("verify","verified")]:
        stage_dir=c.RUN/"schedule"/day/stage
        start=read(stage_dir/"START.json")
        rec=read(stage_dir/"RECEIPT.json")
        answer=read(root/"jobs"/stage/"OUTCOME.json")
        require(rec["response"]==answer and rec["exit_code"]==0
                and rec["start_sha256"]==sha(stage_dir/"START.json")
                and start["day"]==day and start["policy"]["policy_id"]==settings["policy_id"]
                and rec["status"]==answer["status"]==status and answer["diagnostic"] is False
                and answer["policy_id"]==settings["policy_id"] and answer["candidate_sha256"]==key
                and answer["adapter_sha256"]==row["adapter_sha256"], "Scheduled stage mismatch")
    return dict(kind="promoted",day=day,adapter_sha256=row["adapter_sha256"],
                candidate_sha256=key,adapter_path=str(folder/"adapters/adapters.safetensors"),
                candidate_path=str(manifest))


def resolve(pin):
    if pin==seed():
        import eval_game
        ck=eval_game.checkpoint("new",5)
        require(ck["adapter_sha256"]==c.ADAPTER and ck["candidate_sha256"]==c.ADAPTER_MANIFEST,
                "Supervised seed changed")
        return dict(ck,kind="seed")
    require(pin["kind"]=="promoted","Unsupported policy")
    day=check_day(pin["day"])
    report=c.RUN/"comparisons"/day/"DECISION.json"
    _artifact(report,pin["decision_sha256"])
    d=read(report)
    import neutral
    require(d.get("prompt_condition")=="neutral" and d.get("system_sha256")==neutral.SYSTEM_SHA
            and d.get("task_sha256")==neutral.TASK_SHA
            and d["decision"]["status"]=="promoted" and not d["decision"]["reasons"]
            and d["day"]==day and d["candidate_sha256"]==pin["candidate_sha256"]
            and d["candidate_adapter_sha256"]==pin["adapter_sha256"],"Wrong promotion proof")
    verified=candidate(day,d["parent"])
    require(all(verified[k]==pin[k] for k in ("adapter_sha256","candidate_sha256")),"Active adapter changed")
    return verified


def _commit(before, actor, action, stage):
    """The caller holds the exclusive scheduler lock; compare-and-swap and preserve rollback."""
    require(pointer()==before and actor!=before["current"],"Stale or unchanged checkpoint")
    resolve(actor)
    generation=before["generation"]+1
    change_id=f"{generation:06d}-{stage}-{action}"
    history=base()/"changes"/(change_id+".json")
    new=dict(generation=generation,current=actor,previous=before["current"],operation=action,change_id=change_id)
    write(history,dict(previous=before,next=new,utc=datetime.now(timezone.utc).isoformat()))
    new["change_sha256"]=sha(history)
    fd,temp=tempfile.mkstemp(dir=base(),prefix=".new-policy-")
    try:
        with os.fdopen(fd,"w",encoding="utf8") as f:
            json.dump(new,f,sort_keys=True,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        require(pointer()==before,"Stale comparison")
        os.replace(temp,base()/"ACTIVE.json")
        if os.name=="posix":
            directory=os.open(base(),os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    require(pointer()==new,"Atomic switch did not persist")
    return new


def install(before, day, report_hash):
    path=c.RUN/"comparisons"/check_day(day)/"DECISION.json"
    _artifact(path,report_hash)
    d=read(path)
    require(d["parent"]==before["current"] and d["generation"]==before["generation"]
            and d["decision"]["status"]=="promoted" and not d["decision"]["reasons"],
            "Unsuccessful or stale comparison")
    pin=dict(kind="promoted",day=day,candidate_sha256=d["candidate_sha256"],
             adapter_sha256=d["candidate_adapter_sha256"],decision_sha256=report_hash)
    return _commit(before,pin,"promote",day)


def rollback(expected,day):
    before=pointer()
    require(before["current"]["adapter_sha256"]==expected and before["previous"] is not None,
            "Incorrect rollback head")
    return _commit(before,before["previous"],"rollback",check_day(day))
