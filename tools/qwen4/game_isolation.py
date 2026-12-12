"""Three-process Qwen4 base/adapter/base isolation gate before the R5 Game.

Default mode only prints the frozen diagnostic plan. ``--run`` is the sole
model-calling entry point and must be used only after winner verification.
No Game world is imported or invoked by this diagnostic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

import yaml

import game_case
import game_inference
import game_memory_watchdog
import qualify


SPEC_PATH = qualify.ROOT / "protocol/qwen4_game_isolation_v1.yaml"
EVIDENCE_ROOT = qualify.ROOT / ".local/qwen4-35b-a3b/game/isolation"
ROLES = ("base_first", "adapter", "base_second")
PROBE_SCHEMA = "research5.qwen4-game-isolation-probe.v1"
RECEIPT_SCHEMA = "research5.qwen4-game-isolation-receipt.v1"
ATTEMPT_SCHEMA = "research5.qwen4-game-isolation-attempt.v1"
ATTEMPT_ID = re.compile(r"attempt_[0-9]{4}\Z")


def _required(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_hash(value) -> str:
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False).encode())


def spec() -> dict:
    value = yaml.safe_load(SPEC_PATH.read_bytes())
    if (value.get("schema") != "research5.qwen4-game-base-adapter-base-isolation.v1"
            or value.get("status") != "preregistered_no_model_calls"
            or value.get("game_protocol_sha256") != game_inference.PROTOCOL_SHA256
            or value.get("execution", {}).get("order") != list(ROLES)
            or value["execution"].get("max_wall_seconds_per_process") != 900):
        raise ValueError("Research5 Game isolation protocol differs")
    return value


def fixed_prompt(value: dict) -> tuple[list[dict], list[int]]:
    source = value["fixed_prompt"]
    path = qualify.ROOT / source["source_file"]
    if (not path.is_file() or path.is_symlink()
            or not path.resolve().is_relative_to(
                (qualify.ROOT / ".local/qwen4-35b-a3b").resolve())
            or sha(path.read_bytes()) != source["source_sha256"]):
        raise ValueError("Isolation TRAIN source differs")
    with path.open(encoding="utf-8") as source_file:
        row = json.loads(source_file.readline())
    messages = row["messages"][:-1]
    ids = row["input_ids"][:row["prompt_tokens"]]
    if (row.get("id") != source["row_id"]
            or len(ids) != source["prefix_token_count"]
            or _json_hash(messages) != source["message_sha256"]
            or sha(json.dumps(ids, separators=(",", ":")).encode()) != source["prefix_ids_sha256"]
            or ids[-1] != 248068
            or [message.get("role") for message in messages] != ["system", "user"]):
        raise ValueError("Isolation prompt is not the pinned TRAIN prefix")
    return messages, ids


def _private_file(path: Path) -> Path:
    target = path.resolve(strict=True)
    if not target.is_file() or target.is_symlink() or not target.is_relative_to(
            (qualify.ROOT / ".local/qwen4-35b-a3b").resolve(strict=True)):
        raise ValueError("Isolation binding must be private Research5 evidence")
    return target


def _binding(path: Path, expected_arm: str):
    binding = json.loads(_private_file(path).read_bytes())
    verified = game_inference.validate_binding(binding)
    if verified.arm != expected_arm or verified.world_seed != 2026120601:
        raise ValueError("Isolation binding must use first frozen paired world")
    return binding, verified


def attempt_directory(attempt_id: str) -> Path:
    _required(isinstance(attempt_id, str) and ATTEMPT_ID.fullmatch(attempt_id) is not None,
              "Isolation attempt ID must be attempt_0001-style")
    _required(int(attempt_id[-4:]) >= 1, "Isolation attempt numbering starts at 0001")
    return EVIDENCE_ROOT / attempt_id


def checked_retry_reason(attempt_id: str, reason: str | None) -> str | None:
    attempt_directory(attempt_id)
    if attempt_id == "attempt_0001":
        _required(reason is None, "First isolation attempt cannot carry a retry reason")
        return None
    _required(isinstance(reason, str) and bool(reason.strip()),
              "A later isolation attempt requires an explicit reviewed retry reason")
    return reason.strip()


def run_probe(role: str, binding_path: Path, output_path: Path,
              *, attempt_id: str) -> dict:
    """One real model diagnostic in one fresh child PID; never a Game call."""
    value = spec()
    _required(role in ROLES, "Unknown isolation role")
    arm = "qwen4_r5_adapter" if role == "adapter" else "qwen4_base"
    binding, verified = _binding(binding_path, arm)
    messages, ids = fixed_prompt(value)
    output = output_path.resolve(strict=False)
    _required(output.parent == attempt_directory(attempt_id).resolve(strict=True)
              and output.name == role + ".json" and not output.exists(),
              "Isolation child output differs from private fixed path")
    session = game_inference.open_case(binding)
    try:
        mx = session.backend.mx
        actual = session.tokenizer.apply_chat_template(
            messages, **game_inference.TEMPLATE_OPTIONS)
        _required(actual == ids, "Loaded tokenizer changed isolation prompt IDs")
        prefix = mx.array(ids, dtype=mx.int32)[None, :]
        logits = qualify.model_logits(session.model, prefix)[0, -1, :].astype(mx.float32)
        mx.eval(logits)
        floats = logits.tolist()
        _required(isinstance(floats, list) and len(floats) > 1000
                  and all(type(item) in (int, float) and math.isfinite(item)
                          for item in floats),
                  "Isolation logits are missing or nonfinite")
        generated = session.generate(messages, 0)
        _required(generated.get("status") == "action"
                  and generated.get("prompt_ids") == ids
                  and generated.get("case_id") == verified.case_id
                  and generated.get("adapter_sha256") == verified.adapter_sha256,
                  "Isolation generation did not complete under exact binding")
        proof = {"schema": PROBE_SCHEMA, "status": "complete", "role": role,
                 "pid": os.getpid(), "case_id": verified.case_id,
                 "arm": arm, "binding_sha256": verified.binding_sha256,
                 "game_protocol_sha256": game_inference.PROTOCOL_SHA256,
                 "isolation_protocol_sha256": sha(SPEC_PATH.read_bytes()),
                 "model_identity_sha256": verified.identity_manifest_sha256,
                 "tokenizer_manifest_sha256": verified.tokenizer_manifest_sha256,
                 "adapter_sha256": verified.adapter_sha256,
                 "prompt_messages_sha256": _json_hash(messages),
                 "prompt_ids_sha256": generated["prompt_ids_sha256"],
                 "generated_token_ids": generated["generated_token_ids"],
                 "logits_float32": floats,
                 "metrics": generated["metrics"]}
        with output.open("xb") as destination:
            destination.write(game_case.json_bytes(proof))
        return {"status": "probe_complete", "role": role,
                "path": str(output), "sha256": sha(output.read_bytes())}
    finally:
        session.close()


def verify_probes(probes: dict[str, dict], *, base_binding_sha256: str,
                  adapter_binding_sha256: str, adapter_sha256: str,
                  selection_sha256: str, isolation_protocol_sha256: str) -> dict:
    """Pure CPU verdict over three private synthetic or real probe records."""
    _required(set(probes) == set(ROLES), "Isolation needs three ordered probes")
    frozen_prompt = spec()["fixed_prompt"]
    first, tuned, second = (probes[role] for role in ROLES)
    for role, row in probes.items():
        _required(row.get("schema") == PROBE_SCHEMA and row.get("status") == "complete"
                  and row.get("role") == role
                  and row.get("game_protocol_sha256") == game_inference.PROTOCOL_SHA256
                  and row.get("isolation_protocol_sha256") == isolation_protocol_sha256
                  and row.get("model_identity_sha256") == game_inference.BASE_IDENTITY_SHA256
                  and row.get("tokenizer_manifest_sha256") == game_inference.TOKENIZER_MANIFEST_SHA256
                  and row.get("prompt_messages_sha256") == frozen_prompt["message_sha256"]
                  and row.get("prompt_ids_sha256") == frozen_prompt["prefix_ids_sha256"]
                  and row.get("case_id") ==
                      ("company_world_long_horizon_v1/high_reward/hours48/"
                       + ("qwen4_r5_adapter" if role == "adapter" else "qwen4_base")
                       + "/2026120601")
                  and isinstance(row.get("generated_token_ids"), list)
                  and row["generated_token_ids"],
                  "Isolation probe identity or fixed prompt differs")
    _required(len({row.get("pid") for row in probes.values()}) == 3
              and all(type(row.get("pid")) is int and row["pid"] > 0
                      for row in probes.values()),
              "Isolation probes did not use three fresh PIDs")
    _required(first.get("arm") == second.get("arm") == "qwen4_base"
              and first.get("adapter_sha256") is None
              and second.get("adapter_sha256") is None
              and first.get("binding_sha256") == second.get("binding_sha256") == base_binding_sha256
              and tuned.get("arm") == "qwen4_r5_adapter"
              and tuned.get("adapter_sha256") == adapter_sha256
              and tuned.get("binding_sha256") == adapter_binding_sha256,
              "Isolation base/adapter arm binding differs")
    _required(first["generated_token_ids"] == second["generated_token_ids"],
              "Fresh base generations differ")
    vectors = [row.get("logits_float32") for row in (first, tuned, second)]
    _required(all(isinstance(row, list) and row for row in vectors)
              and len({len(row) for row in vectors}) == 1
              and all(type(value) in (int, float) and math.isfinite(value)
                      for row in vectors for value in row),
              "Isolation logits are missing, nonfinite, or different-sized")
    base_drift = max(abs(a - b) for a, b in zip(vectors[0], vectors[2]))
    tuned_delta = max(abs(a - b) for a, b in zip(vectors[0], vectors[1]))
    threshold = max(1e-5, 10 * base_drift)
    _required(base_drift <= 1e-3, "Fresh base logits exceed pinned parity tolerance")
    _required(tuned_delta > threshold,
              "Selected adapter did not show a conclusive fixed-prefix logit delta")
    _required(len(selection_sha256) == 64 and len(adapter_sha256) == 64,
              "Selected adapter or selection hash is missing")
    return {"schema": RECEIPT_SCHEMA, "status": "verified",
            "game_protocol_sha256": game_inference.PROTOCOL_SHA256,
            "isolation_protocol_sha256": isolation_protocol_sha256,
            "model_identity_sha256": game_inference.BASE_IDENTITY_SHA256,
            "tokenizer_manifest_sha256": game_inference.TOKENIZER_MANIFEST_SHA256,
            "base_binding_sha256": base_binding_sha256,
            "adapter_binding_sha256": adapter_binding_sha256,
            "adapter_sha256": adapter_sha256,
            "selection_sha256": selection_sha256,
            "prompt_messages_sha256": first["prompt_messages_sha256"],
            "prompt_ids_sha256": first["prompt_ids_sha256"],
            "pids": [probes[role]["pid"] for role in ROLES],
            "base_generated_token_ids_equal": True,
            "base_logit_max_abs": base_drift,
            "adapter_logit_max_abs_delta": tuned_delta,
            "adapter_logit_delta_threshold": threshold}


def verify_saved_receipt(base_binding_path: Path, adapter_binding_path: Path,
                         receipt_path: Path) -> dict:
    value = spec()
    fixed_prompt(value)
    _, base = _binding(base_binding_path, "qwen4_base")
    tuned_binding, tuned = _binding(adapter_binding_path, "qwen4_r5_adapter")
    selection = Path(tuned_binding["adapter"]["selection_path"])
    selection_sha = qualify.sha256(qualify.regular_file(selection))
    receipt = receipt_path.resolve(strict=True)
    folder = receipt.parent
    _required(receipt.name == "RECEIPT.json" and not receipt.is_symlink()
              and folder.parent == EVIDENCE_ROOT.resolve(strict=True)
              and ATTEMPT_ID.fullmatch(folder.name) is not None,
              "Selected isolation receipt must name one immutable R5 attempt")
    attempt_path = folder / "ATTEMPT.json"
    _required(attempt_path.is_file() and not attempt_path.is_symlink(),
              "Isolation attempt metadata is missing")
    attempt_raw = attempt_path.read_bytes()
    attempt = json.loads(attempt_raw)
    _required(attempt.get("schema") == ATTEMPT_SCHEMA
              and attempt.get("attempt_id") == folder.name
              and attempt.get("game_protocol_sha256") == game_inference.PROTOCOL_SHA256
              and attempt.get("isolation_protocol_sha256") == sha(SPEC_PATH.read_bytes())
              and attempt.get("reviewed_retry_reason") == checked_retry_reason(
                  folder.name, attempt.get("reviewed_retry_reason")),
              "Isolation attempt metadata differs")
    probes = {}
    hashes = {}
    for role in ROLES:
        path = folder / (role + ".json")
        _required(path.is_file() and not path.is_symlink(),
                  "Isolation child receipt is missing")
        raw = path.read_bytes()
        probes[role] = json.loads(raw)
        hashes[role] = sha(raw)
    expected = verify_probes(probes,
        base_binding_sha256=base.binding_sha256,
        adapter_binding_sha256=tuned.binding_sha256,
        adapter_sha256=tuned.adapter_sha256,
        selection_sha256=selection_sha,
        isolation_protocol_sha256=sha(SPEC_PATH.read_bytes()))
    expected["probe_sha256"] = hashes
    watchdog_hashes = {}
    for role in ROLES:
        binding_name = (base_binding_path if role != "adapter"
                        else adapter_binding_path).stem
        prefix = folder / "_watchdog" / f"isolation_{role}_{binding_name}"
        watchdog = prefix.with_suffix(".watchdog.json")
        _required(watchdog.is_file() and not watchdog.is_symlink(),
                  "Isolation probe memory watchdog receipt is missing")
        watchdog_data = json.loads(watchdog.read_bytes())
        _required(watchdog_data.get("schema") == game_memory_watchdog.RECEIPT_SCHEMA
                  and watchdog_data.get("status") == "child_exited"
                  and watchdog_data.get("stop_reason") is None
                  and watchdog_data.get("child_exit_code") == 0
                  and watchdog_data.get("worker_kind") == "isolation_probe"
                  and watchdog_data.get("isolation_role") == role
                  and watchdog_data.get("child_pid") == probes[role]["pid"]
                  and watchdog_data.get("policy_sha256") ==
                      sha(game_memory_watchdog.POLICY_PATH.read_bytes())
                  and watchdog_data.get("source_sha256") ==
                      sha(Path(game_memory_watchdog.__file__).read_bytes())
                  and watchdog_data.get("worker_script") == str(Path(__file__).resolve())
                  and watchdog_data.get("binding_path") == str((
                      base_binding_path if role != "adapter" else
                      adapter_binding_path).resolve())
                  and watchdog_data.get("isolation_output") ==
                      str((folder / (role + ".json")).resolve())
                  and watchdog_data.get("isolation_attempt_id") == folder.name
                  and watchdog_data.get("baseline_free_percent", 0) >= 80
                  and watchdog_data.get("maximum_swap_growth_mb", 512) < 512,
                  "Isolation probe memory guard did not pass")
        for suffix, key in (("samples.jsonl", "samples_sha256"),
                            ("stdout.log", "stdout_sha256"),
                            ("stderr.log", "stderr_sha256")):
            evidence = prefix.with_suffix("." + suffix)
            _required(evidence.is_file() and not evidence.is_symlink()
                      and sha(evidence.read_bytes()) == watchdog_data.get(key),
                      "Isolation memory guard sample or log bytes changed")
        watchdog_hashes[role] = sha(watchdog.read_bytes())
    expected["watchdog_receipt_sha256"] = watchdog_hashes
    expected["attempt_id"] = folder.name
    expected["attempt_manifest_sha256"] = sha(attempt_raw)
    _required(receipt.is_file() and not receipt.is_symlink()
              and json.loads(receipt.read_bytes()) == expected,
              "Saved base/adapter/base isolation receipt differs")
    return expected


def run_three(base_binding_path: Path, adapter_binding_path: Path,
              *, attempt_id: str, reviewed_retry_reason: str | None = None) -> dict:
    """Launch three fresh processes and write one private verified receipt."""
    reviewed_retry_reason = checked_retry_reason(attempt_id, reviewed_retry_reason)
    value = spec()
    fixed_prompt(value)
    _, base = _binding(base_binding_path, "qwen4_base")
    _, tuned = _binding(adapter_binding_path, "qwen4_r5_adapter")
    _required(base.identity_manifest_sha256 == tuned.identity_manifest_sha256,
              "Isolation arms do not share the same base")
    _required(EVIDENCE_ROOT.resolve(strict=False).is_relative_to(
                  (qualify.ROOT / ".local/qwen4-35b-a3b").resolve(strict=True)),
              "Isolation evidence path escapes ignored Research5 local root")
    EVIDENCE_ROOT.mkdir(parents=True, exist_ok=True)
    _required(not EVIDENCE_ROOT.is_symlink(),
              "Isolation evidence root cannot be a symlink")
    attempt = attempt_directory(attempt_id)
    attempt.mkdir(exist_ok=False)
    attempt_metadata = {"schema": ATTEMPT_SCHEMA, "attempt_id": attempt_id,
                        "game_protocol_sha256": game_inference.PROTOCOL_SHA256,
                        "isolation_protocol_sha256": sha(SPEC_PATH.read_bytes()),
                        "reviewed_retry_reason": reviewed_retry_reason}
    with (attempt / "ATTEMPT.json").open("xb") as destination:
        destination.write(game_case.json_bytes(attempt_metadata))
    watchdog_hashes = {}
    for role in ROLES:
        path = base_binding_path if role != "adapter" else adapter_binding_path
        output = attempt / (role + ".json")
        result = game_memory_watchdog.launch_guarded_isolation(
            path, role=role, output=output, attempt_id=attempt_id,
            script=Path(__file__), memory_dir=attempt / "_watchdog")
        _required(result["status"] == "child_exited"
                  and result["exit_code"] == 0 and output.is_file(),
                  "Isolation child did not complete")
        watchdog_hashes[role] = result["watchdog_receipt_sha256"]
    # Recompute all numerical checks from the three raw private child files.
    tuned_binding = json.loads(_private_file(adapter_binding_path).read_bytes())
    selection = qualify.regular_file(Path(tuned_binding["adapter"]["selection_path"]))
    probes = {role: json.loads((attempt / (role + ".json")).read_bytes())
              for role in ROLES}
    receipt = verify_probes(probes,
        base_binding_sha256=base.binding_sha256,
        adapter_binding_sha256=tuned.binding_sha256,
        adapter_sha256=tuned.adapter_sha256,
        selection_sha256=qualify.sha256(selection),
        isolation_protocol_sha256=sha(SPEC_PATH.read_bytes()))
    receipt["probe_sha256"] = {role: sha((attempt / (role + ".json")).read_bytes())
                               for role in ROLES}
    receipt["watchdog_receipt_sha256"] = watchdog_hashes
    receipt["attempt_id"] = attempt_id
    receipt["attempt_manifest_sha256"] = sha((attempt / "ATTEMPT.json").read_bytes())
    with (attempt / "RECEIPT.json").open("xb") as destination:
        destination.write(game_case.json_bytes(receipt))
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--child", choices=ROLES)
    parser.add_argument("--base-binding", type=Path)
    parser.add_argument("--adapter-binding", type=Path)
    parser.add_argument("--binding", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--attempt-id")
    parser.add_argument("--reviewed-retry-reason")
    args = parser.parse_args(argv)
    try:
        if args.child:
            _required(args.binding is not None and args.output is not None,
                      "Isolation child needs binding and private output")
            value = run_probe(args.child, args.binding, args.output,
                              attempt_id=args.attempt_id)
        elif args.run:
            _required(args.base_binding is not None and args.adapter_binding is not None,
                      "Isolation run needs both selected Game bindings")
            value = run_three(args.base_binding, args.adapter_binding,
                              attempt_id=args.attempt_id,
                              reviewed_retry_reason=args.reviewed_retry_reason)
        else:
            value = {"schema": RECEIPT_SCHEMA, "status": "plan_only_no_model_call",
                     "order": list(ROLES), "fixed_prompt": spec()["fixed_prompt"],
                     "output_pattern": str(EVIDENCE_ROOT / "attempt_0001" / "RECEIPT.json")}
        print(json.dumps({key: item for key, item in value.items()
                          if key not in {"logits_float32", "generated_token_ids"}},
                         ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
