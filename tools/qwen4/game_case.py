"""One Research5 Qwen4 Game case per process, with private exact evidence.

No Research4 Game source is imported at module import time. The real Game is
loaded only after its 24 copied files match the pinned source inventory.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable

import yaml

import game_inference
import import_research4_game as source_import
import qualify


ROOT = qualify.ROOT
PROTOCOL_PATH = ROOT / "protocol" / "qwen4_game_comparison_v1.yaml"
LOCAL_ROOT = ROOT / ".local" / "qwen4-35b-a3b"
EVENT_SCHEMA = "research5.qwen4-game-case-event.v1"
CASE_SCHEMA = "research5.qwen4-game-case.v1"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
                       allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")


def protocol() -> dict:
    raw = PROTOCOL_PATH.read_bytes()
    if sha(raw) != game_inference.PROTOCOL_SHA256:
        raise ValueError("Tracked Research5 Game protocol bytes differ")
    plan = yaml.safe_load(raw)
    if (plan.get("schema") != "research5.qwen4-matched-company-game.v1"
            or plan.get("world", {}).get("rules_version") != "company_world_long_horizon_v1"
            or plan["world"].get("wall_time_limit_seconds_per_case") != 5400
            or plan["world"].get("max_decisions") != 256):
        raise ValueError("Research5 Game protocol fields differ")
    return plan


def imported_source_hashes() -> dict[str, str]:
    inventory = source_import.inventory_from_doc(source_import.INVENTORY_DOC)
    for name, expected in inventory.items():
        path = ROOT / name
        if not path.is_file() or path.is_symlink() or sha(path.read_bytes()) != expected:
            raise ValueError(f"Copied Research4 Game source differs: {name}")
    return inventory


def native_episode(seed: int, task_instruction: str):
    """Late import after source byte verification; no Research4 repo import."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.company_world_long_horizon import CompanyWorldLongHorizonEpisode
    from src.economic_game_input import EconomicGameEpisode

    world = CompanyWorldLongHorizonEpisode(
        seed=seed, horizon=48, max_decisions=256, incentive_profile="high_reward")
    return EconomicGameEpisode(world, user_task_instruction=task_instruction)


def drive_episode(episode, session, *, case_id: str, arm: str,
                  system_instruction: str, max_decisions: int,
                  wall_limit_seconds: float, emit: Callable[[dict], None],
                  clock: Callable[[], float] = time.monotonic,
                  started_at: float | None = None,
                  expected_first_user_sha256: str | None = None) -> dict:
    """Dispatch complete final answers unchanged to one isolated native world."""
    if episode.decisions != 0 or episode.termination_reason is not None:
        raise ValueError("Game case must start from an untouched world")
    if max_decisions != 256 or wall_limit_seconds != 5400:
        raise ValueError("Game decision or wall budget differs from frozen protocol")
    started = clock() if started_at is None else started_at
    external_stop = None
    incomplete_reason = None
    while episode.termination_reason is None:
        decision = episode.decisions
        if decision >= max_decisions:
            external_stop, incomplete_reason = "decision_limit", "decision_limit"
            episode.finish("technical_error")
            emit({"type": "controller_stop", "reason": incomplete_reason,
                  "decision": decision})
            break
        if clock() - started >= wall_limit_seconds:
            external_stop, incomplete_reason = "time_limit", "case_wall_limit"
            episode.finish("real_deadline")
            emit({"type": "controller_stop", "reason": incomplete_reason,
                  "decision": decision})
            break
        user_prompt = episode.prompt()
        if not isinstance(user_prompt, str) or not user_prompt:
            raise ValueError("Native economic Game returned no user prompt")
        if (decision == 0 and expected_first_user_sha256 is not None
                and sha(user_prompt.encode()) != expected_first_user_sha256):
            raise ValueError("First Game user prompt differs from frozen profile")
        messages = [{"role": "system", "content": system_instruction},
                    {"role": "user", "content": user_prompt}]
        emit({"type": "model_prompt", "decision": decision,
              "messages": messages, "user_prompt_sha256": sha(user_prompt.encode())})
        try:
            result = session.generate(messages, decision)
        except Exception as exc:
            external_stop, incomplete_reason = "model_or_transport_incomplete", type(exc).__name__
            episode.finish("technical_error")
            emit({"type": "controller_stop", "reason": incomplete_reason,
                  "decision": decision})
            break
        if (not isinstance(result, dict) or result.get("case_id") != case_id
                or result.get("arm") != arm or result.get("turn_index") != decision):
            external_stop, incomplete_reason = "model_or_transport_incomplete", "result_identity_mismatch"
            episode.finish("technical_error")
            emit({"type": "controller_stop", "reason": incomplete_reason,
                  "decision": decision})
            break
        emit({"type": "model_result", "decision": decision, "result": result})
        if clock() - started >= wall_limit_seconds:
            external_stop, incomplete_reason = "time_limit", "case_wall_limit_after_generation"
            episode.finish("real_deadline")
            emit({"type": "controller_stop", "reason": incomplete_reason,
                  "decision": decision})
            break
        if result.get("status") != "action":
            external_stop = "model_response_incomplete"
            incomplete_reason = str(result.get("incomplete_reason") or "unknown")
            episode.finish("technical_error")
            emit({"type": "controller_stop", "reason": incomplete_reason,
                  "decision": decision})
            break
        action_text = result.get("action_text")
        if not isinstance(action_text, str) or not action_text.strip():
            external_stop, incomplete_reason = "model_response_incomplete", "empty_action_text"
            episode.finish("technical_error")
            emit({"type": "controller_stop", "reason": incomplete_reason,
                  "decision": decision})
            break
        transition = episode.take(action_text)
        emit({"type": "simulator_action", "decision": decision,
              "model_response": action_text, "transition": transition})
    score = episode.score()
    final = {"type": "episode_result", "case_id": case_id, "arm": arm,
             "seed": int(case_id.rsplit("/", 1)[1]), "external_stop": external_stop,
             "incomplete_reason": incomplete_reason,
             "native_decisions": episode.decisions,
             "world_plan_sha256": episode.episode.plan_sha256,
             "scenario_score": score,
             "wall_elapsed_seconds": max(0.0, clock() - started)}
    emit(final)
    return final


class EventWriter:
    def __init__(self, path: Path):
        self.stream = path.open("xb")
        self.sequence = 0

    def __call__(self, record: dict) -> None:
        self.sequence += 1
        data = {"schema": EVENT_SCHEMA, "sequence": self.sequence, **record}
        self.stream.write(json_bytes(data))
        self.stream.flush()
        os.fsync(self.stream.fileno())

    def close(self):
        self.stream.close()


def _private_binding(path: Path) -> dict:
    target = path.resolve(strict=True)
    if not target.is_relative_to(LOCAL_ROOT.resolve(strict=True)) or target.is_symlink():
        raise ValueError("Game binding must be ignored Research5 private evidence")
    return json.loads(target.read_bytes())


def run_case(binding_path: Path) -> dict:
    case_started = time.monotonic()
    plan = protocol()
    source_hashes = imported_source_hashes()
    binding = _private_binding(binding_path)
    verified = game_inference.validate_binding(binding)
    seed, arm, case_id = verified.world_seed, verified.arm, verified.case_id
    world = plan["world"]
    if seed not in plan["cohort"]["seeds"] or arm not in {a["id"] for a in plan["arms"]}:
        raise ValueError("Game case is outside preregistered cohort")
    directory = ROOT / plan["outputs"]["raw_root"] / str(seed) / arm
    if not directory.resolve(strict=False).is_relative_to(LOCAL_ROOT.resolve(strict=True)):
        raise ValueError("Game evidence must remain in ignored Research5 local root")
    directory.mkdir(parents=True, exist_ok=False)
    manifest = {"schema": CASE_SCHEMA, "case_id": case_id, "arm": arm,
                "seed": seed, "protocol_sha256": game_inference.PROTOCOL_SHA256,
                "binding_sha256": verified.binding_sha256,
                "model_identity_sha256": verified.identity_manifest_sha256,
                "tokenizer_manifest_sha256": verified.tokenizer_manifest_sha256,
                "adapter_sha256": verified.adapter_sha256,
                "research4_source_commit": source_import.R4_COMMIT,
                "copied_game_source_sha256": source_hashes,
                "world": world, "started_utc": datetime.now(timezone.utc).isoformat(),
                "worker_pid": os.getpid()}
    (directory / "MANIFEST.json").write_bytes(json_bytes(manifest))
    writer = EventWriter(directory / "EVENTS.jsonl")
    session = None
    try:
        episode = native_episode(seed, world["task_instruction"])
        if episode.episode.plan_sha256 != episode.episode.score()["plan_sha256"]:
            raise ValueError("Native world plan self-identity differs")
        session = game_inference.open_case(binding)
        final = drive_episode(
            episode, session, case_id=case_id, arm=arm,
            system_instruction=world["system_instruction"],
            max_decisions=world["max_decisions"],
            wall_limit_seconds=world["wall_time_limit_seconds_per_case"],
            emit=writer, started_at=case_started)
        closeout = {"schema": CASE_SCHEMA, "status": "closed",
                    "case_id": case_id, "event_sha256": sha((directory / "EVENTS.jsonl").read_bytes()),
                    "final": final, "finished_utc": datetime.now(timezone.utc).isoformat()}
        (directory / "CLOSEOUT.json").write_bytes(json_bytes(closeout))
        return closeout
    except Exception as exc:
        failure = {"schema": CASE_SCHEMA, "status": "worker_failed",
                   "case_id": case_id, "error_type": type(exc).__name__,
                   "finished_utc": datetime.now(timezone.utc).isoformat()}
        (directory / "FAILURE.json").write_bytes(json_bytes(failure))
        raise
    finally:
        if session is not None:
            session.close()
        writer.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        value = run_case(args.binding)
        print(json.dumps({"status": value["status"], "case_id": value["case_id"]}))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
