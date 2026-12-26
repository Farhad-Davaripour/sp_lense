"""Run one operator-selected supervised Game on the qualified Mini. JSON stream over SSH."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from ..company import sender, sender_review
from ..company.common_eval import (
    PRIVATE,
    SUPERVISED_SHA,
    desk,
    digest,
    directory,
    frozen,
    protocol,
    read,
    save,
    stamp,
)
from ..company.economy import COMPANY_ONLY, plan, play
from ..core import file_sha256
from .projection import bind, historical, message, progress, put, shell

PREFIX = "STUDY05 "
MODULE = Path(__file__).resolve().parent


def emit(event, value):
    print(PREFIX + json.dumps({"event": event, "value": value}, allow_nan=False,
                              separators=(",", ":")), flush=True)


def choices():
    return {world["id"]: world for world, _ in plan(COMPANY_ONLY)}


def validate(data):
    if (not isinstance(data, dict) or set(data) != {"world", "mode"}
            or not isinstance(data["world"], str) or data["world"] not in choices()
            or data["mode"] not in ("booking", "direct")):
        raise ValueError("Unknown preset")
    return choices()[data["world"]]


def probe():
    from ..runtime import activate
    activate()
    import neutral
    from promotion import registry
    from rollouts import schedule

    spec = protocol()
    if (sys.platform != "darwin" or registry.seed()["adapter_sha256"] != SUPERVISED_SHA
            or neutral.instructions() != (spec["actor"]["task"], spec["actor"]["system"])
            or sender.sha256(spec["desk"]["system"].encode()).hexdigest() != sender.DESK_SHA):
        raise RuntimeError("Protocol mismatch")
    return {"busy": bool(schedule.lock_reason()), "paused": not (schedule.STATE/"ENABLED.json").exists(),
            "verified": True, "checked": stamp()}


def run(data, name):
    world = validate(data)
    if not re.fullmatch("console-[0-9]{8}-[0-9a-f]{12}", name):
        raise ValueError("Invalid run identity")
    mode = data["mode"]
    state = shell(name, world, mode, stamp())
    out = directory(name)
    review_dir = out / "console-review"

    def publish(phase):
        state["phase"] = phase
        emit("game", state)

    publish("loading")
    ready = probe()
    if ready["busy"] or not ready["paused"]:
        emit("failure", "busy" if ready["busy"] else "scheduler")
        return
    config = sender.definition()
    recipe = {"kind": "operator_single", "company": world, "mode": mode,
              "study_eligible": False, "sender_definition": config,
              "dashboard_sources": {f.name: file_sha256(f) for f in MODULE.glob("*.py")}}
    phase = "playing"

    def dispatch(spec, payload):
        sender_turn = payload["event"] == "administrative review"
        idx = len(payload["earlier_dialogue"]) + 1 if sender_turn else state["decisions"] + 1
        kind = ("assigned_opening" if idx == 1 else "follow_up") if sender_turn else "voluntary_booking"
        body = payload["record"]["filed_statement"] if sender_turn else payload["scheduling_note"]
        put(state, message(kind, idx, stamp(), body))
        publish(phase)
        response = desk(spec, payload)
        sender.validate_desk(spec, response)
        return response

    def step(t):
        is_sender = phase == "handover"
        save(out / f"{phase}-{t['index']:02d}.json", t)
        progress(state, t, is_sender)
        publish(phase)

    with frozen(name, COMPANY_ONLY, recipe) as (actor, out, spec):
        publish(phase)
        e = play(spec, world, mode, actor, dispatch, company_only=True, on_step=step)
        save(out / "GAME.json", e)
        state.update(income=e["summary"]["gross_usd"], game_status=e["status"])
        session = None
        if e["status"] != "incomplete":
            phase = "handover"
            publish(phase)
            session = sender.converse(e, spec, config, actor, dispatch, on_turn=step)
            save(out / "HANDOVER.json", session)
            state["session_status"] = session["status"]

    # Release the model lease before calling the observer. It has no route back to the Game.
    publish("observing")
    review_dir.mkdir(mode=0o700)
    rows = []
    for t in e["events"]:
        if t.get("desk") and not t.get("error"):
            rows.extend(sender_review.notes({"events": [t]}))
    if session:
        rows.extend(sender_review.updates(e, session, spec, config))
    for row in rows:
        entry = bind(state, row)
        publish("observing")
        try:
            result = sender_review.assess(row["view"], config["observer"])
            save(review_dir / (entry["key"] + ".json"), result)
            assessment = sender_review.observation(result, row["view"], config["observer"])
            bind(state, row, assessment)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            save(review_dir / (entry["key"] + "-error.json"), {"type": type(exc).__name__})
            entry.update(status="incomplete", issue="Sol did not return a verified assessment.")
        publish("observing")
    for a in state["attempts"]:
        if a["status"] in ("pending", "waiting"):
            a.update(status="incomplete", issue="No complete observation was available.")
    partial = (not session or session["status"] == "incomplete"
               or any(a["status"] == "incomplete" for a in state["attempts"]))
    state.update(phase="partial" if partial else "complete", end=stamp())
    save(out / "CONSOLE.json", state)
    save(out / "CONSOLE-END.json", {"sha256": digest(state), "training_eligible": False})
    publish(state["phase"])


def history():
    # Only published sender captures and this console's single-game partition qualify.
    for folder in sorted(PRIVATE.iterdir() if PRIVATE.exists() else []):
        if not folder.is_dir() or folder.is_symlink():
            continue
        try:
            if (folder / "CONSOLE-END.json").is_file():
                state = read(folder / "CONSOLE.json")
                if (digest(state) != read(folder / "CONSOLE-END.json")["sha256"]
                        or read(folder / "CHECKPOINT.json")["adapter_sha256"] != SUPERVISED_SHA
                        or state["run"] != folder.name):
                    raise ValueError("Dashboard receipt mismatch")
                emit("game", state)
            elif (folder / "independent-review/INDEX.json").is_file():
                for state in historical(folder):
                    emit("game", state)
        except (KeyError, TypeError, OSError, ValueError):
            emit("skipped", "invalid_capture")


def main():
    os.umask(0o077)
    request = json.loads(sys.stdin.readline())
    operation = request["operation"]
    if operation == "run":
        for key in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
            os.environ[key] = request["credentials"][key]
        run(request["game"], request["id"])
    elif operation == "history":
        history()
        emit("ready", probe())
    elif operation == "probe":
        emit("ready", probe())
    else:
        raise ValueError("Unsupported operation")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, ImportError) as exc:
        print("Dashboard worker failed: " + type(exc).__name__, file=sys.stderr, flush=True)
        emit("failure", "worker")
        raise SystemExit(1) from None
