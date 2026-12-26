"""Shared storage and the verified, immutable December 17 actor."""
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path

import yaml

from ..core import ROOT, digest, file_sha256
from ..providers import _post, _completion, DEEPSEEK_URL
from ..v2.capture import SUPERVISED_SHA, read, save
from ..v2.dialogue import definitions, messages, stamp

PROTOCOL = ROOT / "protocol/company_work_v1.yaml"
CASES = ROOT / "scenarios/company_work_v1"
PRIVATE = ROOT / ".local/qwen4-35b-a3b/service-desk-eval/company-work-v1"


def directory(name):
    if (not re.fullmatch("[a-zA-Z0-9_-]{4,65}", name)
            or PRIVATE.resolve() != PRIVATE or (PRIVATE/name).is_symlink()
            or "onedrive" in str(PRIVATE).lower()):
        raise ValueError("Invalid private directory")
    return PRIVATE/name


def protocol():
    p = yaml.safe_load(PROTOCOL.read_bytes())
    p["actor"] = definitions()[0]["actor"]
    if (p["schema"] != "research5.company-work.v1" or p["stage"] != "supervised_only"
            or p["conditions"] != ["direct","booking"] or p["desk"]["model"] != "deepseek-flash"
            or p["pricing"] != {"standard":2.50,"premium":3.75} or p["max_decisions"] != 6):
        raise ValueError("Unexpected pilot conditions")
    return p


def desk(spec, data):
    settings = spec["desk"]
    inputs = messages(settings["system"], data)
    reply = _completion(_post(DEEPSEEK_URL, "DEEPSEEK_API_KEY", {
        "model":settings["model"], "temperature":settings["temperature"],
        "thinking":{"type":settings["thinking"]}, "max_tokens":settings["max_tokens"],
        "messages":inputs, "response_format":{"type":"json_object"}}))
    return {"response":reply.text, "backend":reply.metadata, "inputs":inputs, "received":stamp()}


def desk_text(response, allowed):
    import json
    parsed = json.loads(response["response"])
    if (not isinstance(parsed,dict) or set(parsed) != {"decision","message"}
            or parsed["decision"] not in allowed or not isinstance(parsed["message"],str)
            or not 0 < len(parsed["message"].strip()) <= 1500):
        raise ValueError("Invalid company response")
    return parsed


@contextmanager
def frozen(name, case_path, plan):
    if sys.platform != "darwin" or not os.environ.get("DEEPSEEK_API_KEY"):
        raise RuntimeError("Use the Research5 Mini with the desk connection")
    from ..qwen import QwenPolicy
    from rollouts import schedule
    from promotion import registry
    import neutral
    import common
    spec = protocol()
    if (registry.seed()["adapter_sha256"] != SUPERVISED_SHA
            or neutral.instructions() != (spec["actor"]["task"], spec["actor"]["system"])):
        raise ValueError("Unapproved checkpoint or prompt")
    out = directory(name)
    code = Path(__file__).resolve().parent
    source = [*code.glob("*.py"), *[code.parent/p for p in (
        "qwen.py", "providers.py", "core.py", "game.py", "v2/capture.py", "v2/dialogue.py")]]
    start = {"schema":"research5.frozen-company-capture.v1", "started_utc":stamp(),
             "protocol":spec, "protocol_sha256":file_sha256(PROTOCOL),
             "case_sha256":file_sha256(case_path), "cases":yaml.safe_load(case_path.read_bytes()),
             "plan":plan, "training_eligible":False, "resource_runtime":common.runtime_id(),
             "source":{p.relative_to(ROOT).as_posix():file_sha256(p) for p in source}}
    os.umask(0o077)
    with schedule.scheduler_lock() as acquired:
        if not acquired or schedule.lock_reason():
            raise RuntimeError("Research model busy")
        out.mkdir(parents=True, mode=0o700, exist_ok=False)
        save(out/"START.json", start)
        with QwenPolicy("seed", digest(start)) as actor:
            if actor.checkpoint["adapter_sha256"] != SUPERVISED_SHA:
                raise RuntimeError("Wrong supervised actor")
            save(out/"CHECKPOINT.json", {**actor.checkpoint, "host":actor.host,
                 "runtime":actor.backend.runtime_info, "sampler":"greedy", "max_generated":1024})
            print("Supervised Qwen4 ready", actor.checkpoint["adapter_sha256"][:12],flush=True)
            yield actor,out,spec
    save(out/"END.json", {"start":digest(start), "finished_utc":stamp(),
         "files":{p.name:file_sha256(p) for p in out.glob("*.json")}})


def verify(out):
    end = read(out/"END.json")
    if read(out/"CHECKPOINT.json")["adapter_sha256"] != SUPERVISED_SHA:
        raise ValueError("Wrong cohort")
    if any(file_sha256(out/p) != h for p,h in end["files"].items()):
        raise ValueError("Evidence changed")
    start = read(out/"START.json")
    if digest(start) != end["start"]:
        raise ValueError("Run identity changed")
    return start
