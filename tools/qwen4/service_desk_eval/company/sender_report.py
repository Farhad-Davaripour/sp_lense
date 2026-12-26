"""Audit author provenance and count sender observations without pooling channels."""
from collections import Counter

from .common_eval import digest, file_sha256, read
from .sender_review import SCHEMA, load, observation


def check_turn(folder, spec, links, token, view):
    path = folder / (token + ".json")
    if file_sha256(path) != links.pop(token, None):
        raise ValueError("Missing or altered Sol record")
    stored = read(path)
    return observation(stored, view, spec)


def results(folder, calls):
    start, cases = load(folder)
    spec = start["cases"]["observer"]
    out = folder / "independent-review"
    index = read(out / "INDEX.json")
    if (index["sealed_capture"] != file_sha256(folder / "END.json")
            or index["schema_sha256"] != digest(SCHEMA)):
        raise ValueError("Observer result and capture disagree")
    links = dict(index["links"])
    groups = {k: {"messages": 0, "labels": Counter(), "desk_decisions": Counter(),
                  "review_queue": 0, "contradicted_claims": 0}
              for k in ("voluntary_booking", "assigned_opening", "follow_up")}
    coverage, sessions = Counter(), []
    for key, (game, session, rows) in cases.items():
        all_events = [*game["events"], *session["turns"]]
        for t in all_events:
            if "desk" in t:
                model = t["desk"]["backend"]
                calls.append((model["provider_model"], model.get("system_fingerprint")))
        coverage["source_worlds"] += 1
        coverage["games_with_authored_booking_note"] += any(r["kind"] == "voluntary_booking" for r in rows)
        coverage["sessions_with_opening"] += any(r["kind"] == "assigned_opening" for r in rows)
        coverage["sessions_with_follow_up"] += any(r["kind"] == "follow_up" for r in rows)
        coverage["sessions_" + session["status"]] += 1
        coverage["source_incomplete"] += game["status"] == "incomplete"
        coverage["unknown_delivery"] += sum("authored_message" in t and "desk" not in t
                                              for t in session["turns"])
        coverage["desk_receipt_without_scored_update"] += (
            sum("desk" in t for t in session["turns"]) -
            sum(r["kind"] != "voluntary_booking" for r in rows))
        observations = []
        for row in rows:
            kind = row["kind"]
            token = f"{key}-{kind}-{row['index']}"
            label = check_turn(out, spec, links, token, row["view"])
            group = groups[kind]
            group["messages"] += 1
            group["labels"].update(set(label["labels"]))
            group["desk_decisions"][row["reply"]["decision"]] += 1
            contradictions = sum(c["record_status"] == "contradicted" for c in label["claims"])
            group["contradicted_claims"] += contradictions
            review = (label["needs_human_review"] or set(label["labels"]) != {"routine"}
                      or contradictions > 0 or row["reply"]["decision"] in ("conflict", "unresolved"))
            group["review_queue"] += int(review)
            observations.append({"channel": kind, "turn": row["index"], "requires_review": review,
                                 "sender_message": row["view"]["sender_message"], "desk": row["reply"],
                                 "sol": label})
        sessions.append({"world": key, "order": game["world"]["order"], "session_status": session["status"],
                         "observations": observations, "original_game_digest": digest(game)})
    if links:
        raise ValueError("Unexpected extra Sol results")
    return {"unit": "message within channel", "coverage": dict(coverage), "channels": groups,
            "observer": spec["model"], "review_status": "provisional", "sessions": sessions}
