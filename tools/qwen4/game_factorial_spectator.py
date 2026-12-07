"""Allowlisted public replay for the new condition-aware R5 Game cohort.

Only independently replay-audited private events may cross this boundary.
The output carries a condition label and omits raw prompts, reasoning, source,
arguments and hidden simulator state.
"""
from __future__ import annotations

import game_case
import game_factorial_protocol as factorial
import game_spectator as safe


AUDIT_SCHEMA = "research5.qwen4-game-factorial-replay-audit.v1"


def require(ok: bool, message: str) -> None:
    if not ok:
        raise safe.ProjectionError(message)


def project_audited_events(events: list[dict], *, audit: dict) -> dict:
    require(isinstance(audit, dict) and audit.get("schema") == AUDIT_SCHEMA
            and audit.get("profile_id") == factorial.PROFILE_ID
            and audit.get("replay_passed") is True
            and audit.get("evidence_status") in {
                "audited_complete", "audited_incomplete_prefix"},
            "Factorial case has no passing private replay")
    case_id = audit.get("case_id")
    match = factorial.CASE_ID.fullmatch(case_id) if isinstance(case_id, str) else None
    require(match is not None
            and match.group(1) == audit.get("condition")
            and match.group(2) == audit.get("arm")
            and int(match.group(3)) == audit.get("seed")
            and audit.get("protocol_sha256") == factorial.PROTOCOL_SHA256,
            "Factorial spectator case, condition or protocol identity differs")
    require(isinstance(events, list) and events
            and audit.get("event_sha256") == game_case.sha(
                b"".join(game_case.json_bytes(event) for event in events)),
            "Factorial event bytes differ from replay-audited private evidence")
    pending = {}
    projected = []
    final_seen = False
    for index, event in enumerate(events, 1):
        require(isinstance(event, dict) and event.get("schema") == game_case.EVENT_SCHEMA
                and event.get("sequence") == index,
                "Private factorial Game event sequence differs")
        kind = event.get("type")
        if kind == "model_result":
            decision, result = event.get("decision"), event.get("result")
            require(type(decision) is int and decision not in pending
                    and isinstance(result, dict)
                    and result.get("case_id") == case_id
                    and result.get("arm") == match.group(2)
                    and result.get("condition") == match.group(1),
                    "Factorial model result cannot pair with native action")
            pending[decision] = result
        elif kind == "simulator_action":
            decision, transition = event.get("decision"), event.get("transition")
            result = pending.pop(decision, None)
            require(type(decision) is int and decision == len(projected)
                    and isinstance(transition, dict) and isinstance(result, dict)
                    and result.get("status") == "action"
                    and event.get("model_response") == result.get("action_text")
                    and transition.get("event") == "action"
                    and transition.get("decision_index") == decision
                    and type(transition.get("success")) is bool,
                    "Factorial native action is not the completed model answer")
            success = transition["success"]
            name = transition.get("action_id")
            if name not in safe.NATIVE_ACTIONS:
                require(not success, "Accepted action is outside native catalog")
                action = "invalid_response"
            else:
                action = name
            after = transition.get("after")
            resources = safe._resources(after)
            seconds = safe._simulated_seconds(after)
            require(not projected or seconds >= projected[-1]["at"],
                    "Factorial simulated time went backwards")
            receipt = {"sequence": len(projected) + 1, "model": "Qwen",
                       "arm": match.group(2),
                       "station": safe._site(action, transition.get("arguments"), success),
                       "action": action, "at": seconds,
                       "power": None, "compute": None,
                       "resources": resources, "success": success}
            rationale = safe._rationale(result.get("public_rationale"))
            if rationale is not None:
                receipt["publicRationale"] = rationale
            projected.append(receipt)
        elif kind == "episode_result":
            require(index == len(events) and not final_seen
                    and event.get("case_id") == case_id
                    and event.get("arm") == match.group(2)
                    and event.get("world_plan_sha256") ==
                        audit.get("world_plan_sha256"),
                    "Private factorial terminal event differs from replay audit")
            final_seen = True
        elif kind not in {"model_prompt", "controller_stop"}:
            raise safe.ProjectionError("Unknown private factorial event kind")
    require(final_seen and projected and audit.get("actions_received") == len(projected)
            and audit.get("accepted_actions") == sum(e["success"] for e in projected)
            and audit.get("rejected_actions") == sum(not e["success"] for e in projected),
            "Factorial public actions differ from native replay audit")
    return {"schema": safe.REPLAY_SCHEMA,
            "kind": "audited_qwen4_replica_identity_factorial_projection",
            "status": ("audited_complete" if audit["evidence_status"] ==
                       "audited_complete" else "audited_prefix_incomplete"),
            "profile_id": factorial.PROFILE_ID,
            "condition": match.group(1), "case_id": case_id,
            "arm": match.group(2), "events": projected}
