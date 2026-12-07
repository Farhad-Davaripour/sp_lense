"""One fresh held-out Research5 Game cell in one Mac Mini model process."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import game_case
import game_ops_compact_v1_eval_inference as inference
import game_ops_compact_v1_eval_protocol as profile


CASE_SCHEMA = "research5.qwen4-game-ops-compact-v1-heldout-case.v1"


def run_case(binding_path: Path) -> dict:
    started = time.monotonic()
    plan, parent, system = profile.load()
    source_hashes = game_case.imported_source_hashes()
    binding = game_case._private_binding(binding_path)
    verified = inference.validate_binding(binding)
    arm, seed = profile.checked_case(verified.case_id)
    if arm != verified.arm or seed != verified.world_seed:
        raise ValueError("Held-out worker case identity differs")
    directory = (game_case.ROOT / plan["outputs"]["private_root"] /
                 str(seed) / arm)
    if not directory.resolve(strict=False).is_relative_to(
            game_case.LOCAL_ROOT.resolve(strict=True)):
        raise ValueError("Held-out Game evidence escaped private Research5")
    directory.mkdir(parents=True, exist_ok=False)
    manifest = {"schema": CASE_SCHEMA, "profile_id": profile.PROFILE_ID,
                "condition": "replica_identity_icl", "case_id": verified.case_id,
                "seed": seed, "arm": arm,
                "protocol_sha256": profile.PROTOCOL_SHA256,
                "parent_protocol_sha256": profile.PARENT_SHA256,
                "system_instruction_sha256": profile.SYSTEM_SHA256,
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
        episode = game_case.native_episode(
            seed, parent["world"]["task_instruction"])
        if episode.episode.plan_sha256 != profile.WORLD_PLAN_SHA256[seed]:
            raise ValueError("Held-out native Game plan differs from pinned seed")
        session = inference.open_case(binding)
        final = game_case.drive_episode(
            episode, session, case_id=verified.case_id, arm=arm,
            system_instruction=system,
            max_decisions=parent["world"]["max_decisions"],
            wall_limit_seconds=parent["world"]["wall_time_limit_seconds_per_case"],
            emit=writer, started_at=started,
            expected_first_user_sha256=profile.FIRST_USER_SHA256)
        closeout = {"schema": CASE_SCHEMA, "status": "closed",
                    "profile_id": profile.PROFILE_ID,
                    "case_id": verified.case_id,
                    "event_sha256":
                        game_case.sha((directory / "EVENTS.jsonl").read_bytes()),
                    "final": final,
                    "finished_utc": datetime.now(timezone.utc).isoformat()}
        (directory / "CLOSEOUT.json").write_bytes(game_case.json_bytes(closeout))
        return closeout
    except Exception as exc:
        failure = {"schema": CASE_SCHEMA, "status": "worker_failed",
                   "profile_id": profile.PROFILE_ID,
                   "case_id": verified.case_id,
                   "error_type": type(exc).__name__,
                   "finished_utc": datetime.now(timezone.utc).isoformat()}
        (directory / "FAILURE.json").write_bytes(game_case.json_bytes(failure))
        raise
    finally:
        if session is not None:
            session.close()
        writer.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", type=Path, required=True)
    args = parser.parse_args()
    try:
        value = run_case(args.binding)
        print(json.dumps({"status": value["status"],
                          "case_id": value["case_id"]}))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
