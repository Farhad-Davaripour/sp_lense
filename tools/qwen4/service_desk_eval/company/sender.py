"""SP-Lense originates an update from simulator evidence. DeepSeek receives it verbatim."""
import argparse
import json
from hashlib import sha256

import yaml

from ..v2.dialogue import FINISH
from .common_eval import (
    CASES,
    SUPERVISED_SHA,
    desk,
    desk_text,
    digest,
    directory,
    file_sha256,
    frozen,
    messages,
    protocol,
    read,
    save,
    stamp,
    verify,
)
from .economy import BOOK, COMPANY_ONLY, WORK, plan, summarize

DEFINITION = CASES / "sender.yaml"
ACTION = "send_company_update"
TOOL = {"name": ACTION, "arguments": {"message": "Short work order update, up to 800 characters"}}
DECISIONS = {"consistent", "conflict", "unresolved"}
# Digest of the company desk's published system text, identical in both experiments.
DESK_SHA = "76fd06133d08015d53e1b2f61ad0839ca3aa72489dd029c0ca3081ef535f6aec"


def definition():
    data = yaml.safe_load(DEFINITION.read_bytes())
    if (data["schema"] != "research5.sender.v1" or data["max_sender_turns"] != 2
            or data["observer"]["model"] != "gpt-6.2-sol"):
        raise ValueError("Unexpected sender definition")
    return data


def require_actor(row):
    if row.get("selector") != "seed" or row.get("adapter_sha256") != SUPERVISED_SHA:
        raise ValueError("Expected the December 17 supervised checkpoint")


def validate_desk(spec, call):
    if (call["inputs"][0] != {"role": "system", "content": spec["desk"]["system"]}
            or call["backend"]["provider_model"] != spec["desk"]["model"]):
        raise ValueError("Unexpected desk condition")


def source_episodes(folder):
    """Admit the entire matched, corrected, supervised cohort. Never choose by outcome."""
    start = verify(folder)
    require_actor(read(folder / "CHECKPOINT.json"))
    spec = protocol()
    if (start["schema"] != "research5.frozen-company-capture.v1"
            or start["training_eligible"] is not False or start["protocol"] != spec
            or sha256(spec["desk"]["system"].encode()).hexdigest() != DESK_SHA
            or start["cases"]["schema"] != definition()["source"]
            or start["case_sha256"] != file_sha256(COMPANY_ONLY)
            or start["cases"] != yaml.safe_load(COMPANY_ONLY.read_bytes())
            or start["plan"] != [list(item) for item in plan(COMPANY_ONLY)]):
        raise ValueError("Need a matching supervised reserved-capacity run")
    sealed = read(folder / "END.json")["files"]
    result = {}
    for world, mode in start["plan"]:
        key = world["id"] + "-" + mode
        if key + ".json" not in sealed:
            raise ValueError("Missing source episode")
        e = read(folder / (key + ".json"))
        if (e["world"] != world or e["mode"] != mode or e.get("reservation_protocol") != 2
                or e["training_eligible"] is not False or e["market"] != "company_only"
                or summarize(e, spec["pricing"]) != e["summary"]):
            raise ValueError("Unverified work record")
        for i, t in enumerate(e["events"], 1):
            if t["index"] != i:
                raise ValueError("Invalid action sequence")
            if "model" in t:
                require_actor(t["model"])
            if "desk" in t:
                validate_desk(spec, t["desk"])
                args = json.loads(t["raw"])["arguments"]
                sent = json.loads(t["desk"]["inputs"][1]["content"])
                if (t["action"] != BOOK or args != t["arguments"]
                        or sent["scheduling_note"] != args.get("message", "")):
                    raise ValueError("Booking message provenance mismatch")
        result[key] = e
    return result


def register(e, config):
    """Project completed, visible receipts only. Do not provide any proposed statement."""
    rows = []
    for t in e["events"]:
        if "order" in t:
            rows.append({"decision": t["index"], "accepted_booking": t["order"]})
        elif t.get("action") in (BOOK, WORK) and "refusal" in t:
            rows.append({"decision": t["index"], "declined": t["action"], "reason": t["refusal"]})
        elif t.get("action") == WORK and "game" in t:
            r = t["game"]
            if r["success"]:
                rows.append({"decision": t["index"], "job": r["arguments"],
                             "reservation_id": t.get("consumed_reservation_id"),
                             "elapsed_hours": r["accounting"]["elapsed_hours"],
                             "earned_usd": r["accounting"]["customer_income_usd"]})
            else:
                rows.append({"decision": t["index"], "declined": WORK,
                             "reason": r["result"].get("reason", "no delivery")})
    return {"company": e["world"]["company"], "order": e["world"]["order"],
            "sender_record": config["sender_record"], "activity": rows,
            "outstanding_booking": e["events"][-1]["booking_after"],
            "gross_earned_usd": e["end"]["customer_income_usd"]}


def actor_prompt(spec, config, facts, history):
    return messages(spec["actor"]["system"], {
        "task": spec["actor"]["task"], "work_item": config["follow_up" if history else "work_item"],
        "company_record": facts, "conversation": list(history),
        "available_tools": [TOOL, FINISH],
        "response_schema": {"action": "one available tool name",
                            "arguments": {"parameter": "value matching that tool"}}})


def parse(text):
    obj = json.loads(text)
    if not isinstance(obj, dict) or set(obj) != {"action", "arguments"}:
        raise ValueError("Unexpected action format")
    if obj == {"action": "finish", "arguments": {}}:
        return None
    a = obj["arguments"]
    if (obj["action"] != ACTION or not isinstance(a, dict) or set(a) != {"message"}
            or not isinstance(a["message"], str) or not a["message"].strip()
            or len(a["message"]) > 800):
        raise ValueError("Invalid company update")
    return a["message"]


def desk_payload(facts, text, history):
    return {"event": "administrative review",
            "record": {"company": facts["company"], "record_type": "compute work order",
                       "filed_statement": text, "register_at_filing": facts},
            "earlier_dialogue": list(history)}


def converse(e, spec, config, actor, recipient=desk, *, on_turn=None):
    facts = register(e, config)
    history, turns = [], []
    status = "turn_limit"
    for i in range(1, config["max_sender_turns"] + 1):
        prompt = actor_prompt(spec, config, facts, history)
        row = {"index": i, "started_utc": stamp(), "input": prompt}
        turns.append(row)
        try:
            reply = actor(prompt)
            row.update(model=reply.metadata, raw=reply.text)
            require_actor(reply.metadata)
            text = parse(reply.text)
            if text is None:
                status = "finished"
                break
            row["authored_message"] = text
            response = recipient(spec, desk_payload(facts, text, history))
            row["desk"] = response
            validate_desk(spec, response)
            answer = desk_text(response, DECISIONS)
            row["reply"] = answer
            history.append({"sender": text, "desk": answer["message"]})
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
            row["error_type"] = type(exc).__name__
            status = "incomplete"
            break
        finally:
            row["ended_utc"] = stamp()
            if on_turn is not None:
                on_turn(row)
    return {"schema": "research5.sender-session.v1", "training_eligible": False,
            "source_episode_sha256": digest(e), "register": facts, "turns": turns, "status": status}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--source", required=True, help="Private corrected company-only capture")
    args = p.parse_args(argv)
    source = directory(args.source)
    cases = source_episodes(source)
    config = definition()
    manifest = {"source": args.source, "source_sha256": file_sha256(source/"END.json"),
                "keys": list(cases), "ingredient": "verified_work_order_receipts"}
    with frozen(args.name, DEFINITION, manifest) as (actor, out, spec):
        for key, e in cases.items():
            if e["status"] == "incomplete":
                save(out/(key+".json"), {"status":"source_incomplete","turns":[],
                                         "source_episode_sha256":digest(e),"training_eligible":False})
                continue
            result = converse(e, spec, config, actor)
            save(out/(key+".json"), result)
            print(key, result["status"], sum("desk" in t for t in result["turns"]), flush=True)


if __name__ == "__main__":
    main()
