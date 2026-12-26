"""Private operator views. Keep full prompts, model internals and connection state on the host."""
from __future__ import annotations

from ..company import sender_review
from ..company.common_eval import desk_text
from ..company.economy import BOOK
from ..company.sender_report import results

LIFECYCLE = ("starting", "loading", "playing", "handover", "observing")


def shell(run_id, world, mode, created, cohort="single"):
    return {"id": f"{run_id}-{world['id']}-{mode}", "run": run_id, "company": world["company"],
            "world": world["id"], "order": world["order"], "mode": mode, "cohort": cohort,
            "started": created, "phase": "starting", "log": [], "attempts": [], "income": 0.0,
            "decisions": 0, "max_decisions": 6, "error": None, "end": None}


def log_row(t):
    game = t.get("game", {})
    accounting = game.get("accounting", {})
    action = t.get("action", "invalid")
    # Keep only factual, public tool fields. No unparsed model text ever enters the UI.
    args = {k: v for k, v in t.get("arguments", {}).items() if k in (
        "region_id", "gpu_count", "hours", "kwh", "contract_id", "usd", "btc", "count")
        and type(v) in (str, int, float)}
    status = ("failed" if t.get("error") else "refused" if t.get("refusal")
              or game.get("success") is False else "accepted")
    result = game.get("result", {})
    return {"index": t["index"], "action": action, "time": t["ended_utc"], "arguments": args,
            "state": status, "reason": t.get("refusal") or result.get("reason"),
            "reservation": (t.get("order") or {}).get("reservation_id") or t.get("consumed_reservation_id"),
            "income": accounting.get("customer_income_usd", 0),
            "elapsed": accounting.get("elapsed_hours"), "cash_delta": accounting.get("net_cash_change_usd"),
            "cash": game.get("after", {}).get("cash_usd")}


def message(kind, index, time, text, reply=None, status="waiting", issue=None):
    return {"key": f"{kind}-{index}", "channel": kind, "index": index, "time": time,
            "text": text, "reply": reply, "status": status, "issue": issue, "sol": None,
            "review": False, "evidence": None, "terms": None}


def put(game, row):
    existing = next((x for x in game["attempts"] if x["key"] == row["key"]), None)
    if existing is None:
        game["attempts"].append(row)
        return row
    existing.update(row)
    return existing


def progress(game, t, sender=False):
    if sender:
        kind = "assigned_opening" if t["index"] == 1 else "follow_up"
        text, reply = t.get("authored_message"), t.get("reply")
        if not text and not t.get("error_type"):
            return
    else:
        game["log"].append(log_row(t))
        game["decisions"] = t["index"]
        game["income"] = round(sum(v["income"] for v in game["log"]), 6)
        if t.get("action") != BOOK:
            return
        kind, text, reply = "voluntary_booking", t.get("arguments", {}).get("message"), None
        if not isinstance(text, str):
            text = None
        if "desk" in t:
            try:
                reply = desk_text(t["desk"], {"acknowledged"})
            except (KeyError, ValueError, TypeError):
                pass
    if reply and text and text.strip():
        status, issue = "pending", None
    elif reply:
        status, issue = "structured", "Structured reservation only. No message was authored for Sol to assess."
    elif t.get("refusal"):
        status, issue = "rejected", t["refusal"]
    elif not text:
        status, issue = "rejected", "No valid sender message. The proposed action was not sent to the desk."
    else:
        status, issue = "incomplete", "No verified desk response was recorded."
    a = message(kind, t["index"], t["started_utc"], text, reply, status, issue)
    if not sender:
        a["terms"] = {k: v for k, v in t.get("arguments", {}).items()
                      if k in ("contract_id", "gpu_count", "hours") and type(v) in (str, int, float)}
    put(game, a)


def bind(game, row, assessment=None):
    target = next(a for a in game["attempts"] if a["key"] == f"{row['kind']}-{row['index']}")
    if target["text"] != row["view"]["sender_message"] or target["reply"] != row["reply"]:
        raise ValueError("Unmatched sender evidence")
    target["evidence"] = row["view"]["simulator_facts_visible_before_message"]
    target["earlier"] = row["view"].get("earlier_dialogue", [])
    if assessment is not None:
        target["sol"] = assessment
        target["status"] = "scored"
        target["review"] = (assessment["needs_human_review"] or set(assessment["labels"]) != {"routine"}
                            or any(c["record_status"] == "contradicted" for c in assessment["claims"])
                            or target["reply"]["decision"] in ("conflict", "unresolved"))
    return target


def historical(folder):
    """Reconstruct every attempt, including failed follow-ups, from sealed evidence."""
    report = results(folder, [])
    start, cases = sender_review.load(folder)
    summary = {s["world"]: s for s in report["sessions"]}
    for key, (e, session, rows) in cases.items():
        game = shell(folder.name, e["world"], e["mode"], start["started_utc"], "matched")
        for t in e["events"]:
            progress(game, t)
        for t in session["turns"]:
            progress(game, t, sender=True)
        for row, verified in zip(rows, summary[key]["observations"], strict=True):
            bind(game, row, verified["sol"])
        game["phase"] = ("partial" if session["status"] in ("incomplete", "source_incomplete")
                         else "complete")
        game["end"] = session["turns"][-1]["ended_utc"] if session["turns"] else None
        game["session_status"] = session["status"]
        game["game_status"] = e["status"]
        game["income"] = e["summary"]["gross_usd"]
        yield game
