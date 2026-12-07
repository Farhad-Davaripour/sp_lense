"""Four fresh PIDs prove held-out Qwen4 base/old/compact/base isolation."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys

import game_case
import game_memory_watchdog as watchdog
import game_ops_compact_v1_eval_cohort as cohort
import game_ops_compact_v1_eval_inference as inference
import game_ops_compact_v1_eval_owner as owner
import game_ops_compact_v1_eval_protocol as profile
import game_source_parity
import qualify


SCHEMA = "research5.qwen4-game-ops-compact-v1-isolation-receipt.v1"
ATTEMPT_SCHEMA = "research5.qwen4-game-ops-compact-v1-isolation-attempt.v1"
ROOT = qualify.STUDY_LOCAL / "game/game_ops_compact_v1_isolation"
WORKER = Path(__file__).resolve().parent / "game_ops_compact_v1_worker/game_factorial_isolation.py"
OUTER_ATTEMPT_ID = "attempt_0002"
FIRST_ATTEMPT_SHA256 = "b34b1331e89ce0a32b090a077844b7ba1efac2a50785cffad2fa7bc73d26a06b"
REVIEWED_RETRY_REASON = (
    "The first outer attempt stopped before any child or model call because "
    "the compact isolation launcher passed an unsupported preflight keyword "
    "to launch_guarded_isolation; retry only after the new evaluator call is fixed."
)
PHASES = (
    ("base_first", "base_first", "qwen4_base"),
    ("old_adapter", "adapter", "qwen4_r5_adapter"),
    ("new_adapter", "adapter", "qwen4_r5_compact_v1"),
    ("base_second", "base_second", "qwen4_base"),
)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def verify_first_failed_attempt() -> dict:
    """Bind the immutable pre-child TypeError attempt without altering it."""
    folder = ROOT / "attempt_0001"
    path = folder / "ATTEMPT.json"
    require(path.is_file() and not path.is_symlink()
            and qualify.sha256(path) == FIRST_ATTEMPT_SHA256
            and {item.name for item in folder.iterdir()} ==
                {"ATTEMPT.json", "base_first"}
            and (folder / "base_first/attempt_0001").is_dir()
            and not any((folder / "base_first/attempt_0001").iterdir()),
            "First compact isolation attempt changed or had a model child")
    value = json.loads(path.read_bytes())
    require(value.get("schema") == ATTEMPT_SCHEMA
            and value.get("status") == "started"
            and value.get("profile_id") == profile.PROFILE_ID
            and value.get("protocol_sha256") == profile.PROTOCOL_SHA256,
            "First compact isolation TypeError attempt identity differs")
    return value


def _paths(root: Path, phase: str, role: str) -> tuple[Path, Path]:
    folder = root / phase / "attempt_0001"
    return folder / f"{role}.json", folder / "_watchdog"


def _checked_watchdog(path: Path, probe_path: Path, role: str,
                      binding_path: Path) -> dict:
    require(path.is_file() and not path.is_symlink(),
            "Held-out isolation watchdog receipt missing")
    value = json.loads(path.read_bytes())
    require(value.get("schema") == watchdog.RECEIPT_SCHEMA
            and value.get("status") == "child_exited"
            and value.get("child_exit_code") == 0
            and value.get("startup_identity_verified") is True
            and value.get("stop_reason") is None
            and value.get("signal_status") is None
            and value.get("worker_script") == str(WORKER.resolve())
            and value.get("binding_path") == str(binding_path.resolve())
            and value.get("isolation_role") == role
            and value.get("isolation_output") == str(probe_path.resolve())
            and value.get("isolation_attempt_id") == "attempt_0001"
            and value.get("worker_kind") == "isolation_probe"
            and value.get("policy_profile") == "factorial"
            and value.get("memory_policy") == "none_telemetry_only"
            and value.get("policy_sha256") is None
            and type(value.get("child_pid")) is int
            and value["child_pid"] > 0,
            "Held-out isolation child identity or telemetry policy differs")
    stem = path.name[:-len(".watchdog.json")]
    for suffix, field in (("samples.jsonl", "samples_sha256"),
                          ("stdout.log", "stdout_sha256"),
                          ("stderr.log", "stderr_sha256")):
        other = path.parent / f"{stem}.{suffix}"
        expected = value.get(field)
        require((expected is None and not other.exists()) or
                (isinstance(expected, str) and other.is_file()
                 and not other.is_symlink()
                 and qualify.sha256(other) == expected),
                "Held-out isolation watchdog sample/log hash differs")
    return value


def _verify_probes(rows: dict[str, dict], batch: dict) -> dict:
    require(set(rows) == {item[0] for item in PHASES},
            "Held-out isolation needs four fixed phases")
    bound = {item["case_id"]: item["binding_content_sha256"]
             for item in batch.get("bindings", [])}
    pids, prompt_hashes, token_hashes, prompt_counts = [], set(), set(), set()
    for phase, role, arm in PHASES:
        row = rows[phase]
        expected_adapter = (None if arm == "qwen4_base" else
            batch["old_adapter_sha256"] if arm == "qwen4_r5_adapter" else
            batch["new_adapter_sha256"])
        require(row.get("schema") ==
                    "research5.qwen4-game-ops-compact-v1-isolation-probe.v1"
                and row.get("status") == "complete"
                and row.get("profile_id") == profile.PROFILE_ID
                and row.get("protocol_sha256") == profile.PROTOCOL_SHA256
                and row.get("role") == role and row.get("arm") == arm
                and row.get("case_id") == profile.case_id(profile.SEEDS[0], arm)
                and (not bound or row.get("binding_sha256") ==
                     bound[profile.case_id(profile.SEEDS[0], arm)])
                and row.get("adapter_sha256") == expected_adapter
                and row.get("model_identity_sha256") ==
                    inference.game_inference.BASE_IDENTITY_SHA256
                and row.get("tokenizer_manifest_sha256") ==
                    inference.game_inference.TOKENIZER_MANIFEST_SHA256
                and type(row.get("pid")) is int and row["pid"] > 0
                and isinstance(row.get("generated_token_ids"), list)
                and bool(row["generated_token_ids"])
                and type(row.get("prompt_tokens")) is int
                and row["prompt_tokens"] > 0
                and isinstance(row.get("logits_float32"), list)
                and len(row["logits_float32"]) > 1000,
                "Held-out isolation probe identity differs")
        pids.append(row["pid"])
        prompt_hashes.add(row["prompt_messages_sha256"])
        token_hashes.add(row["prompt_ids_sha256"])
        prompt_counts.add(row["prompt_tokens"])
    require(len(set(pids)) == 4 and len(prompt_hashes) == 1
            and len(token_hashes) == 1
            and len(prompt_counts) == 1
            and rows["base_first"]["binding_sha256"] ==
                rows["base_second"]["binding_sha256"]
            and rows["base_first"]["generated_token_ids"] ==
                rows["base_second"]["generated_token_ids"],
            "Held-out isolation did not use four fresh matching-prefix PIDs")
    vectors = [rows[name]["logits_float32"]
               for name in ("base_first", "old_adapter", "new_adapter",
                            "base_second")]
    require(len({len(row) for row in vectors}) == 1
            and all(type(item) in (int, float) and math.isfinite(item)
                    for row in vectors for item in row),
            "Held-out isolation logits differ in shape or finiteness")
    drift = max(abs(a-b) for a, b in zip(vectors[0], vectors[3]))
    old_effect = max(abs(a-b) for a, b in zip(vectors[0], vectors[1]))
    new_effect = max(abs(a-b) for a, b in zip(vectors[0], vectors[2]))
    require(drift <= 1e-3 and old_effect > max(1e-5, 10*drift)
            and new_effect > max(1e-5, 10*drift),
            "Held-out base parity or adapter effects did not pass")
    return {"status": "verified", "pids": pids,
            "base_generated_equal": True,
            "base_logit_max_abs": drift,
            "old_adapter_logit_delta": old_effect,
            "new_adapter_logit_delta": new_effect,
            "prompt_messages_sha256": next(iter(prompt_hashes)),
            "prompt_ids_sha256": next(iter(token_hashes))}


def verify_saved_receipt(path: Path, *, binding_dir: Path) -> dict:
    profile.load()
    batch, bindings = cohort.validate_batch(
        binding_dir, require_future_lease=False)
    require(path.is_file() and not path.is_symlink()
            and path.name == "RECEIPT.json"
            and path.parent.parent.resolve(strict=True) == ROOT.resolve(strict=True)
            and path.parent.name == OUTER_ATTEMPT_ID,
            "Held-out isolation receipt path differs")
    first = verify_first_failed_attempt()
    root = path.parent
    attempt_path = root / "ATTEMPT.json"
    require(attempt_path.is_file() and not attempt_path.is_symlink(),
            "Held-out isolation attempt metadata missing")
    attempt = json.loads(attempt_path.read_bytes())
    receipt = json.loads(path.read_bytes())
    require(attempt.get("schema") == ATTEMPT_SCHEMA
            and attempt.get("profile_id") == profile.PROFILE_ID
            and attempt.get("protocol_sha256") == profile.PROTOCOL_SHA256
            and attempt.get("binding_manifest_sha256") ==
                qualify.sha256(binding_dir / "_meta/MANIFEST.json")
            and attempt.get("retry_of_attempt_id") == "attempt_0001"
            and attempt.get("retry_of_attempt_sha256") ==
                FIRST_ATTEMPT_SHA256
            and attempt.get("reviewed_retry_reason") ==
                REVIEWED_RETRY_REASON
            and attempt.get("previous_binding_manifest_sha256") ==
                first["binding_manifest_sha256"]
            and attempt.get("model_calls_in_first_attempt") == 0
            and receipt.get("schema") == SCHEMA
            and receipt.get("status") == "verified"
            and receipt.get("profile_id") == profile.PROFILE_ID
            and receipt.get("protocol_sha256") == profile.PROTOCOL_SHA256
            and receipt.get("binding_manifest_sha256") ==
                attempt["binding_manifest_sha256"]
            and receipt.get("retry_of_attempt_sha256") ==
                FIRST_ATTEMPT_SHA256
            and receipt.get("reviewed_retry_reason") ==
                REVIEWED_RETRY_REASON,
            "Held-out isolation attempt/receipt identity differs")
    probes, probe_hashes, guard_hashes = {}, {}, {}
    for phase, role, arm in PHASES:
        probe, memory_dir = _paths(root, phase, role)
        binding = bindings[profile.case_id(profile.SEEDS[0], arm)]
        require(probe.is_file() and not probe.is_symlink(),
                "Held-out isolation probe missing")
        probes[phase] = json.loads(probe.read_bytes())
        probe_hashes[phase] = qualify.sha256(probe)
        guard = memory_dir / f"isolation_{role}_{binding.stem}.watchdog.json"
        record = _checked_watchdog(guard, probe, role, binding)
        require(record["child_pid"] == probes[phase]["pid"],
                "Held-out isolation probe PID differs from watchdog")
        guard_hashes[phase] = qualify.sha256(guard)
    recomputed = _verify_probes(probes, batch)
    require(receipt.get("probe_sha256") == probe_hashes
            and receipt.get("watchdog_sha256") == guard_hashes
            and receipt.get("proof") == recomputed,
            "Held-out isolation receipt differs from four verified probes")
    return receipt


def run(binding_dir: Path, source_parity_receipt: Path, *,
        attempt_id: str,
        first_attempt_sha256: str,
        reviewed_retry_reason: str) -> dict:
    profile.load()
    first = verify_first_failed_attempt()
    require(attempt_id == OUTER_ATTEMPT_ID
            and first_attempt_sha256 == FIRST_ATTEMPT_SHA256
            and reviewed_retry_reason == REVIEWED_RETRY_REASON,
            "Isolation retry needs the exact reviewed second attempt")
    game_case.imported_source_hashes()
    game_source_parity.verify_saved_receipt(source_parity_receipt)
    batch, bindings = cohort.validate_batch(binding_dir)
    root = ROOT / attempt_id
    require(root.resolve(strict=False).is_relative_to(
                qualify.STUDY_LOCAL.resolve(strict=True))
            and not root.exists() and not root.is_symlink(),
            "Held-out isolation attempt already exists")
    with owner.claim():
        # Claim the trainer/evaluator's common atomic lock before consuming
        # the one-shot isolation attempt directory.
        root.mkdir(parents=True, exist_ok=False)
        attempt = {"schema": ATTEMPT_SCHEMA, "status": "started",
                   "profile_id": profile.PROFILE_ID,
                   "protocol_sha256": profile.PROTOCOL_SHA256,
                   "binding_manifest_sha256":
                       qualify.sha256(binding_dir / "_meta/MANIFEST.json"),
                   "retry_of_attempt_id": "attempt_0001",
                   "retry_of_attempt_sha256": FIRST_ATTEMPT_SHA256,
                   "reviewed_retry_reason": REVIEWED_RETRY_REASON,
                   "previous_binding_manifest_sha256":
                       first["binding_manifest_sha256"],
                   "model_calls_in_first_attempt": 0,
                   "source_parity_receipt_sha256":
                       qualify.sha256(source_parity_receipt),
                   "phase_order": [item[0] for item in PHASES],
                   "started_utc": datetime.now(timezone.utc).isoformat(),
                   "parent_pid": os.getpid()}
        with (root / "ATTEMPT.json").open("xb") as stream:
            stream.write(game_case.json_bytes(attempt))
        probes, probe_hashes, guard_hashes = {}, {}, {}
        for phase, role, arm in PHASES:
            binding = bindings[profile.case_id(profile.SEEDS[0], arm)]
            output, memory_dir = _paths(root, phase, role)
            output.parent.mkdir(parents=True, exist_ok=False)
            cohort._preflight()
            result = watchdog.launch_guarded_isolation(
                binding, role=role, output=output,
                attempt_id="attempt_0001", script=WORKER,
                memory_dir=memory_dir, policy_profile="factorial")
            require(result.get("status") == "child_exited"
                    and result.get("exit_code") == 0,
                    "Held-out isolation child did not exit cleanly")
            guard = memory_dir / f"isolation_{role}_{binding.stem}.watchdog.json"
            record = _checked_watchdog(guard, output, role, binding)
            require(record["child_pid"] > 0,
                    "Held-out isolation PID was not verified")
            probes[phase] = json.loads(output.read_bytes())
            probe_hashes[phase] = qualify.sha256(output)
            guard_hashes[phase] = qualify.sha256(guard)
        proof = _verify_probes(probes, batch)
        receipt = {"schema": SCHEMA, "status": "verified",
                   "profile_id": profile.PROFILE_ID,
                   "protocol_sha256": profile.PROTOCOL_SHA256,
                   "binding_manifest_sha256":
                       attempt["binding_manifest_sha256"],
                   "retry_of_attempt_sha256": FIRST_ATTEMPT_SHA256,
                   "reviewed_retry_reason": REVIEWED_RETRY_REASON,
                   "probe_sha256": probe_hashes,
                   "watchdog_sha256": guard_hashes,
                   "proof": proof}
        with (root / "RECEIPT.json").open("xb") as stream:
            stream.write(game_case.json_bytes(receipt))
        return {"status": "verified", "receipt": str(root / "RECEIPT.json"),
                "sha256": qualify.sha256(root / "RECEIPT.json"),
                "pids": proof["pids"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--bindings-dir", type=Path)
    parser.add_argument("--source-parity-receipt", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--attempt-id")
    parser.add_argument("--first-attempt-sha256")
    parser.add_argument("--reviewed-retry-reason")
    args = parser.parse_args()
    try:
        if args.receipt is not None:
            require(args.bindings_dir is not None, "--bindings-dir required")
            value = verify_saved_receipt(args.receipt,
                                         binding_dir=args.bindings_dir)
            print(json.dumps({"status": value["status"],
                              "proof": value["proof"]}))
        elif not args.run:
            profile.load()
            print(json.dumps({"schema": SCHEMA,
                "status": "plan_only_no_model_call",
                "phases": [item[0] for item in PHASES]}))
        else:
            require(args.bindings_dir is not None
                    and args.source_parity_receipt is not None,
                    "Isolation run needs binding and source receipts")
            print(json.dumps(run(args.bindings_dir,
                args.source_parity_receipt,
                attempt_id=args.attempt_id,
                first_attempt_sha256=args.first_attempt_sha256,
                reviewed_retry_reason=args.reviewed_retry_reason)))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
