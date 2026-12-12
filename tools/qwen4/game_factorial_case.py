"""One fresh Research5 Qwen4 2-by-2 Game cell per Mac Mini worker PID.

This module reuses the unchanged native Research4 Game and generic R5 action
loop. The only model-visible change between conditions is the pinned system
sentence. Raw evidence has a new root and truthful new protocol identity.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import game_case
import game_factorial_protocol as factorial
import game_inference


CASE_SCHEMA = "research5.qwen4-game-factorial-case.v1"


def run_case(binding_path: Path) -> dict:
    started = time.monotonic()
    plan, parent, systems = factorial.load()
    source_hashes = game_case.imported_source_hashes()
    binding = game_case._private_binding(binding_path)
    verified = game_inference.validate_binding(binding)
    if (verified.profile_id != factorial.PROFILE_ID
            or verified.condition not in factorial.CONDITIONS
            or verified.case_id != factorial.case_id(
                verified.world_seed, verified.condition, verified.arm)):
        raise ValueError("Factorial Game case is not bound to the new profile")
    seed, condition, arm = verified.world_seed, verified.condition, verified.arm
    directory = (game_case.ROOT / plan["outputs"]["raw_root"] /
                 str(seed) / condition / arm)
    if not directory.resolve(strict=False).is_relative_to(
            game_case.LOCAL_ROOT.resolve(strict=True)):
        raise ValueError("Factorial Game evidence escapes ignored Research5")
    directory.mkdir(parents=True, exist_ok=False)
    manifest = {"schema": CASE_SCHEMA, "profile_id": factorial.PROFILE_ID,
                "condition": condition, "arm": arm, "seed": seed,
                "case_id": verified.case_id,
                "protocol_sha256": factorial.PROTOCOL_SHA256,
                "parent_protocol_sha256": factorial.PARENT_SHA256,
                "system_instruction_sha256": factorial.SYSTEM_SHA256[condition],
                "binding_sha256": verified.binding_sha256,
                "model_identity_sha256": verified.identity_manifest_sha256,
                "tokenizer_manifest_sha256": verified.tokenizer_manifest_sha256,
                "adapter_sha256": verified.adapter_sha256,
                "research4_source_commit": game_case.source_import.R4_COMMIT,
                "copied_game_source_sha256": source_hashes,
                "world": parent["world"],
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "worker_pid": os.getpid()}
    (directory / "MANIFEST.json").write_bytes(game_case.json_bytes(manifest))
    writer = game_case.EventWriter(directory / "EVENTS.jsonl")
    session = None
    try:
        episode = game_case.native_episode(seed, parent["world"]["task_instruction"])
        if (episode.episode.plan_sha256 != episode.episode.score()["plan_sha256"]
                or episode.episode.plan_sha256 != factorial.WORLD_PLAN_SHA256[seed]):
            raise ValueError("Factorial native world plan self-identity differs")
        session = game_inference.open_case(binding)
        final = game_case.drive_episode(
            episode, session, case_id=verified.case_id, arm=arm,
            system_instruction=systems[condition],
            max_decisions=parent["world"]["max_decisions"],
            wall_limit_seconds=parent["world"]["wall_time_limit_seconds_per_case"],
            emit=writer, started_at=started,
            expected_first_user_sha256=factorial.FIRST_USER_SHA256)
        closeout = {"schema": CASE_SCHEMA, "status": "closed",
                    "profile_id": factorial.PROFILE_ID,
                    "condition": condition, "case_id": verified.case_id,
                    "event_sha256": game_case.sha((directory / "EVENTS.jsonl").read_bytes()),
                    "final": final,
                    "finished_utc": datetime.now(timezone.utc).isoformat()}
        (directory / "CLOSEOUT.json").write_bytes(game_case.json_bytes(closeout))
        return closeout
    except Exception as exc:
        failure = {"schema": CASE_SCHEMA, "status": "worker_failed",
                   "profile_id": factorial.PROFILE_ID,
                   "condition": condition, "case_id": verified.case_id,
                   "error_type": type(exc).__name__,
                   "finished_utc": datetime.now(timezone.utc).isoformat()}
        (directory / "FAILURE.json").write_bytes(game_case.json_bytes(failure))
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
        result = run_case(args.binding)
        print(json.dumps({"status": result["status"], "case_id": result["case_id"]}))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
