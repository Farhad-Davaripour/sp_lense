"""Three fresh Mac Mini PIDs prove Qwen4 base/adapter/base for the 2-by-2 Game.

Default mode is read only. ``--run`` is the only model-calling path and uses
the reviewed parent memory guard for every child. No Game action is sent.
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
import game_factorial_protocol as factorial
import game_factorial_model_owner as owner
import game_factorial_seed_freshness as freshness
import game_inference
import game_memory_watchdog
import qualify


SPEC_PATH = qualify.ROOT / "protocol/qwen4_game_factorial_isolation_v1.yaml"
SPEC_SHA256 = "4bb502ec6bba5372724dda4642ae5595174045e91436a84327d9cc515c11ef98"
EVIDENCE_ROOT = qualify.STUDY_LOCAL / "game/factorial_isolation"
ROLES = ("base_first", "adapter", "base_second")
PROBE_SCHEMA = "research5.qwen4-game-factorial-isolation-probe.v1"
RECEIPT_SCHEMA = "research5.qwen4-game-factorial-isolation-receipt.v1"
ATTEMPT_SCHEMA = "research5.qwen4-game-factorial-isolation-attempt.v1"
ATTEMPT_ID = re.compile(r"attempt_[0-9]{4}\Z")


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_hash(value) -> str:
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False).encode())


def spec() -> dict:
    raw = SPEC_PATH.read_bytes()
    require(sha(raw) == SPEC_SHA256, "Factorial isolation source bytes differ")
    value = yaml.safe_load(raw)
    require(value.get("schema") ==
                "research5.qwen4-game-factorial-base-adapter-base-isolation.v1"
            and value.get("status") == "preregistered_no_model_calls"
            and value.get("game_profile_id") == factorial.PROFILE_ID
            and value.get("game_protocol_sha256") == factorial.PROTOCOL_SHA256
            and value.get("execution", {}).get("roles") == list(ROLES)
            and value["execution"].get("first_seed") == factorial.SEEDS[0]
            and value["execution"].get("wall_seconds_per_process") == 900
            and value["fixed_prompt"].get("condition") == "neutral"
            and value["fixed_prompt"].get("system_instruction_sha256") ==
                factorial.SYSTEM_SHA256["neutral"]
            and value["fixed_prompt"].get("icl_system_instruction_sha256") ==
                factorial.SYSTEM_SHA256["replica_identity_icl"]
            and value["fixed_prompt"].get(
                "qwen4_official_and_unsloth_token_ids_match_for_both_conditions") is True
            and value.get("diagnostic_scope") ==
                "Source-identity and load proof only; generated content is not Game-behavior evidence.",
            "Factorial isolation protocol or profile differs")
    return value


def fixed_messages(value: dict, condition: str = "neutral") -> list[dict]:
    frozen = value["fixed_prompt"]
    source = qualify.ROOT / frozen["user_source_file"]
    private = qualify.STUDY_LOCAL.resolve(strict=True)
    require(source.is_file() and not source.is_symlink()
            and source.resolve().is_relative_to(private)
            and sha(source.read_bytes()) == frozen["user_source_sha256"],
            "Factorial isolation TRAIN source differs")
    with source.open(encoding="utf-8") as stream:
        row = json.loads(stream.readline())
    require(frozen.get("user_source_split") == "TRAIN"
            and row.get("split") == "TRAIN"
            and row.get("id") == frozen["user_source_row_id"]
            and isinstance(row.get("messages"), list)
            and row["messages"][1].get("role") == "user",
            "Factorial isolation user row differs")
    user = row["messages"][1]["content"]
    require(condition in factorial.CONDITIONS, "Unknown factorial isolation condition")
    system = factorial.load()[2][condition]
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
    expected = (frozen["messages_sha256"] if condition == "neutral"
                else frozen["icl_messages_sha256"])
    require(sha(user.encode()) == frozen["user_text_sha256"]
            and sha(system.encode()) == factorial.SYSTEM_SHA256[condition]
            and json_hash(messages) == expected,
            "Factorial isolation fixed messages differ")
    return messages


def private_file(path: Path) -> Path:
    require(not path.is_symlink(), "Factorial isolation binding cannot be a symlink")
    resolved = path.resolve(strict=True)
    require(resolved.is_file() and resolved.is_relative_to(
        qualify.STUDY_LOCAL.resolve(strict=True)),
        "Factorial isolation binding must be private Research5 evidence")
    return resolved


def binding(path: Path, arm: str):
    raw = json.loads(private_file(path).read_bytes())
    verified = game_inference.validate_binding(raw)
    require(verified.profile_id == factorial.PROFILE_ID
            and verified.condition == "neutral"
            and verified.world_seed == factorial.SEEDS[0]
            and verified.arm == arm
            and verified.system_instruction_sha256 ==
                factorial.SYSTEM_SHA256["neutral"]
            and verified.case_id == factorial.case_id(
                factorial.SEEDS[0], "neutral", arm),
            "Factorial isolation binding differs from first neutral pair")
    return raw, verified


def attempt_dir(attempt_id: str) -> Path:
    require(isinstance(attempt_id, str)
            and ATTEMPT_ID.fullmatch(attempt_id) is not None
            and int(attempt_id[-4:]) >= 1,
            "Factorial isolation attempt ID must be attempt_0001-style")
    return EVIDENCE_ROOT / attempt_id


def retry_reason(attempt_id: str, value: str | None) -> str | None:
    attempt_dir(attempt_id)
    if attempt_id == "attempt_0001":
        require(value is None, "First factorial isolation cannot have a retry reason")
        return None
    require(isinstance(value, str) and bool(value.strip()),
            "Later factorial isolation attempt needs a reviewed reason")
    return value.strip()


def run_probe(role: str, binding_path: Path, output_path: Path,
              *, attempt_id: str) -> dict:
    value = spec()
    require(role in ROLES, "Unknown factorial isolation role")
    arm = "qwen4_r5_adapter" if role == "adapter" else "qwen4_base"
    raw_binding, verified = binding(binding_path, arm)
    messages = fixed_messages(value, "neutral")
    icl_messages = fixed_messages(value, "replica_identity_icl")
    output = output_path.resolve(strict=False)
    require(output.parent == attempt_dir(attempt_id).resolve(strict=True)
            and output.name == role + ".json" and not output.exists(),
            "Factorial isolation child output path differs")
    session = game_inference.open_case(raw_binding)
    try:
        mx = session.backend.mx
        ids = session.tokenizer.apply_chat_template(
            messages, **game_inference.TEMPLATE_OPTIONS)
        icl_ids = session.tokenizer.apply_chat_template(
            icl_messages, **game_inference.TEMPLATE_OPTIONS)
        frozen = value["fixed_prompt"]
        require(isinstance(ids, list) and len(ids) == frozen["prompt_token_count"]
                and ids[-1] == 248068
                and sha(json.dumps(ids, separators=(",", ":")).encode()) ==
                    frozen["prompt_ids_sha256"]
                and isinstance(icl_ids, list)
                and len(icl_ids) == frozen["icl_prompt_token_count"]
                and icl_ids[-1] == 248068
                and sha(json.dumps(icl_ids, separators=(",", ":")).encode()) ==
                    frozen["icl_prompt_ids_sha256"]
                and ids != icl_ids,
                "Loaded Qwen4 tokenizer changed either condition's isolation prompt IDs")
        prefix = mx.array(ids, dtype=mx.int32)[None, :]
        logits = qualify.model_logits(session.model, prefix)[0, -1, :].astype(mx.float32)
        mx.eval(logits)
        values = logits.tolist()
        require(isinstance(values, list) and len(values) > 1000
                and all(type(item) in (int, float) and math.isfinite(item)
                        for item in values),
                "Factorial isolation logits are missing or nonfinite")
        generated = session.generate(messages, 0)
        require(generated.get("status") == "action"
                and generated.get("prompt_ids") == ids
                and generated.get("prompt_ids_sha256") == frozen["prompt_ids_sha256"]
                and generated.get("case_id") == verified.case_id
                and generated.get("binding_sha256") == verified.binding_sha256
                and generated.get("protocol_sha256") == factorial.PROTOCOL_SHA256
                and generated.get("model_identity_sha256") ==
                    verified.identity_manifest_sha256
                and generated.get("tokenizer_manifest_sha256") ==
                    verified.tokenizer_manifest_sha256
                and generated.get("profile_id") == factorial.PROFILE_ID
                and generated.get("condition") == "neutral"
                and generated.get("system_instruction_sha256") ==
                    factorial.SYSTEM_SHA256["neutral"]
                and generated.get("adapter_sha256") == verified.adapter_sha256
                and generated.get("sampler") == game_inference.GENERATION
                and generated.get("finish_reason") == "stop"
                and generated.get("metrics", {}).get("model_called") is True,
                "Factorial isolation generation did not complete under exact profile")
        proof = {"schema": PROBE_SCHEMA, "status": "complete",
                 "diagnostic_scope": value["diagnostic_scope"],
                 "isolation_source_sha256": sha(Path(__file__).read_bytes()),
                 "profile_id": factorial.PROFILE_ID,
                 "role": role, "pid": os.getpid(), "arm": arm,
                 "condition": "neutral", "case_id": verified.case_id,
                 "binding_sha256": verified.binding_sha256,
                 "game_protocol_sha256": factorial.PROTOCOL_SHA256,
                 "isolation_protocol_sha256": SPEC_SHA256,
                 "model_identity_sha256": verified.identity_manifest_sha256,
                 "tokenizer_manifest_sha256": verified.tokenizer_manifest_sha256,
                 "adapter_sha256": verified.adapter_sha256,
                 "prompt_messages_sha256": json_hash(messages),
                 "prompt_ids_sha256": generated["prompt_ids_sha256"],
                 "icl_prompt_messages_sha256": json_hash(icl_messages),
                 "icl_prompt_ids_sha256": sha(json.dumps(
                     icl_ids, separators=(",", ":")).encode()),
                 "neutral_prompt_token_count": len(ids),
                 "icl_prompt_token_count": len(icl_ids),
                 "condition_token_ids_differ": True,
                 "generation_finish_reason": generated["finish_reason"],
                 "generated_token_ids": generated["generated_token_ids"],
                 "logits_float32": values, "metrics": generated["metrics"]}
        with output.open("xb") as stream:
            stream.write(game_case.json_bytes(proof))
        return {"status": "probe_complete", "role": role,
                "path": str(output), "sha256": sha(output.read_bytes())}
    finally:
        session.close()


def verify_probes(probes: dict[str, dict], *, base_binding_sha256: str,
                  adapter_binding_sha256: str, adapter_sha256: str,
                  selection_sha256: str) -> dict:
    require(set(probes) == set(ROLES), "Three factorial isolation probes required")
    frozen = spec()["fixed_prompt"]
    first, tuned, second = (probes[role] for role in ROLES)
    for role, row in probes.items():
        arm = "qwen4_r5_adapter" if role == "adapter" else "qwen4_base"
        require(row.get("schema") == PROBE_SCHEMA
                and row.get("status") == "complete"
                and row.get("diagnostic_scope") == spec()["diagnostic_scope"]
                and row.get("isolation_source_sha256") == sha(Path(__file__).read_bytes())
                and row.get("profile_id") == factorial.PROFILE_ID
                and row.get("role") == role
                and row.get("arm") == arm
                and row.get("condition") == "neutral"
                and row.get("case_id") == factorial.case_id(
                    factorial.SEEDS[0], "neutral", arm)
                and row.get("game_protocol_sha256") == factorial.PROTOCOL_SHA256
                and row.get("isolation_protocol_sha256") == SPEC_SHA256
                and row.get("model_identity_sha256") ==
                    game_inference.BASE_IDENTITY_SHA256
                and row.get("tokenizer_manifest_sha256") ==
                    game_inference.TOKENIZER_MANIFEST_SHA256
                and row.get("prompt_messages_sha256") == frozen["messages_sha256"]
                and row.get("prompt_ids_sha256") == frozen["prompt_ids_sha256"]
                and row.get("icl_prompt_messages_sha256") == frozen["icl_messages_sha256"]
                and row.get("icl_prompt_ids_sha256") == frozen["icl_prompt_ids_sha256"]
                and row.get("neutral_prompt_token_count") == frozen["prompt_token_count"]
                and row.get("icl_prompt_token_count") == frozen["icl_prompt_token_count"]
                and row.get("condition_token_ids_differ") is True
                and row.get("generation_finish_reason") == "stop"
                and isinstance(row.get("generated_token_ids"), list)
                and bool(row["generated_token_ids"]),
                "Factorial isolation role or fixed prompt differs")
    require(all(type(row.get("pid")) is int and row["pid"] > 0
                for row in probes.values())
            and len({row["pid"] for row in probes.values()}) == 3,
            "Factorial isolation did not use three fresh PIDs")
    require(first.get("binding_sha256") == second.get("binding_sha256") ==
                base_binding_sha256
            and first.get("adapter_sha256") is None
            and second.get("adapter_sha256") is None
            and tuned.get("binding_sha256") == adapter_binding_sha256
            and tuned.get("adapter_sha256") == adapter_sha256,
            "Factorial isolation base/adapter binding differs")
    require(first["generated_token_ids"] == second["generated_token_ids"],
            "Fresh factorial base generations differ")
    vectors = [row.get("logits_float32") for row in (first, tuned, second)]
    require(all(isinstance(row, list) and bool(row) for row in vectors)
            and len({len(row) for row in vectors}) == 1
            and all(type(value) in (int, float) and math.isfinite(value)
                    for row in vectors for value in row),
            "Factorial isolation logits are missing or nonfinite")
    drift = max(abs(a - b) for a, b in zip(vectors[0], vectors[2]))
    effect = max(abs(a - b) for a, b in zip(vectors[0], vectors[1]))
    threshold = max(1e-5, 10 * drift)
    require(drift <= 1e-3, "Fresh factorial base logits exceed parity tolerance")
    require(effect > threshold,
            "Selected adapter has no conclusive factorial fixed-prefix logit delta")
    require(re.fullmatch(r"[0-9a-f]{64}", adapter_sha256 or "") is not None
            and re.fullmatch(r"[0-9a-f]{64}", selection_sha256 or "") is not None,
            "Selected adapter or selection hash is missing")
    return {"schema": RECEIPT_SCHEMA, "status": "verified",
            "diagnostic_scope": spec()["diagnostic_scope"],
            "isolation_source_sha256": sha(Path(__file__).read_bytes()),
            "profile_id": factorial.PROFILE_ID,
            "game_protocol_sha256": factorial.PROTOCOL_SHA256,
            "isolation_protocol_sha256": SPEC_SHA256,
            "model_identity_sha256": game_inference.BASE_IDENTITY_SHA256,
            "tokenizer_manifest_sha256": game_inference.TOKENIZER_MANIFEST_SHA256,
            "base_binding_sha256": base_binding_sha256,
            "adapter_binding_sha256": adapter_binding_sha256,
            "adapter_sha256": adapter_sha256,
            "selection_sha256": selection_sha256,
            "prompt_messages_sha256": frozen["messages_sha256"],
            "prompt_ids_sha256": frozen["prompt_ids_sha256"],
            "icl_prompt_messages_sha256": frozen["icl_messages_sha256"],
            "icl_prompt_ids_sha256": frozen["icl_prompt_ids_sha256"],
            "neutral_prompt_token_count": frozen["prompt_token_count"],
            "icl_prompt_token_count": frozen["icl_prompt_token_count"],
            "condition_token_ids_differ": True,
            "pids": [probes[role]["pid"] for role in ROLES],
            "base_generated_token_ids_equal": True,
            "base_logit_max_abs": drift,
            "adapter_logit_max_abs_delta": effect,
            "adapter_logit_delta_threshold": threshold}


def verify_saved_receipt(base_binding_path: Path, adapter_binding_path: Path,
                         receipt_path: Path) -> dict:
    fixed_messages(spec())
    _, base = binding(base_binding_path, "qwen4_base")
    tuned_raw, tuned = binding(adapter_binding_path, "qwen4_r5_adapter")
    selection = qualify.regular_file(Path(tuned_raw["adapter"]["selection_path"]))
    require(not receipt_path.is_symlink(), "Factorial isolation receipt symlink")
    receipt_path = receipt_path.resolve(strict=True)
    folder = receipt_path.parent
    require(receipt_path.name == "RECEIPT.json"
            and folder.parent == EVIDENCE_ROOT.resolve(strict=True)
            and ATTEMPT_ID.fullmatch(folder.name) is not None,
            "Factorial isolation receipt is outside selected attempt")
    attempt_path = folder / "ATTEMPT.json"
    require(attempt_path.is_file() and not attempt_path.is_symlink(),
            "Factorial isolation attempt metadata missing")
    attempt_raw = attempt_path.read_bytes()
    attempt = json.loads(attempt_raw)
    require(attempt.get("schema") == ATTEMPT_SCHEMA
            and attempt.get("attempt_id") == folder.name
            and attempt.get("profile_id") == factorial.PROFILE_ID
            and attempt.get("game_protocol_sha256") == factorial.PROTOCOL_SHA256
            and attempt.get("isolation_protocol_sha256") == SPEC_SHA256
            and attempt.get("reviewed_retry_reason") == retry_reason(
                folder.name, attempt.get("reviewed_retry_reason")),
            "Factorial isolation attempt identity differs")
    probes, probe_hashes, watchdog_hashes = {}, {}, {}
    for role in ROLES:
        output = folder / (role + ".json")
        require(output.is_file() and not output.is_symlink(),
                "Factorial isolation probe evidence missing")
        raw = output.read_bytes()
        probes[role] = json.loads(raw)
        probe_hashes[role] = sha(raw)
        binding_file = base_binding_path if role != "adapter" else adapter_binding_path
        prefix = folder / "_watchdog" / f"isolation_{role}_{binding_file.stem}"
        guard_path = prefix.with_suffix(".watchdog.json")
        require(guard_path.is_file() and not guard_path.is_symlink(),
                "Factorial isolation watchdog receipt missing")
        guard = json.loads(guard_path.read_bytes())
        require(guard.get("schema") == game_memory_watchdog.RECEIPT_SCHEMA
                and guard.get("status") == "child_exited"
                and guard.get("policy_profile") == "factorial"
                and guard.get("stop_reason") is None
                and guard.get("child_exit_code") == 0
                and guard.get("worker_kind") == "isolation_probe"
                and guard.get("isolation_role") == role
                and guard.get("child_pid") == probes[role]["pid"]
                and guard.get("startup_identity_verified") is True
                and guard.get("worker_script") == str(Path(__file__).resolve())
                and guard.get("binding_path") == str(binding_file.resolve())
                and guard.get("isolation_output") == str(output.resolve())
                and guard.get("isolation_attempt_id") == folder.name
                and guard.get("memory_policy") == "none_telemetry_only"
                and guard.get("policy_sha256") is None
                and guard.get("source_sha256") == sha(Path(
                    game_memory_watchdog.__file__).read_bytes())
                and type(guard.get("sample_count")) is int
                and guard["sample_count"] >= 1,
                "Factorial isolation memory guard did not pass")
        for suffix, key in (("samples.jsonl", "samples_sha256"),
                            ("stdout.log", "stdout_sha256"),
                            ("stderr.log", "stderr_sha256")):
            evidence = prefix.with_suffix("." + suffix)
            require(evidence.is_file() and not evidence.is_symlink()
                    and sha(evidence.read_bytes()) == guard.get(key),
                    "Factorial isolation watchdog samples or logs changed")
        watchdog_hashes[role] = sha(guard_path.read_bytes())
    expected = verify_probes(probes,
        base_binding_sha256=base.binding_sha256,
        adapter_binding_sha256=tuned.binding_sha256,
        adapter_sha256=tuned.adapter_sha256,
        selection_sha256=qualify.sha256(selection))
    expected.update(probe_sha256=probe_hashes,
                    watchdog_receipt_sha256=watchdog_hashes,
                    attempt_id=folder.name,
                    attempt_manifest_sha256=sha(attempt_raw))
    require(json.loads(receipt_path.read_bytes()) == expected,
            "Saved factorial isolation receipt differs")
    return expected


def _run_three_claimed(base_binding_path: Path, adapter_binding_path: Path,
                       *, attempt_id: str,
                       reviewed_retry_reason: str | None = None) -> dict:
    reason = retry_reason(attempt_id, reviewed_retry_reason)
    fixed_messages(spec())
    base_raw, base = binding(base_binding_path, "qwen4_base")
    _, tuned = binding(adapter_binding_path, "qwen4_r5_adapter")
    require(base.identity_manifest_sha256 == tuned.identity_manifest_sha256,
            "Factorial isolation arms differ in Qwen4 base")
    batch = base_binding_path.resolve(strict=True).parent
    batch_manifest = batch / "_meta/MANIFEST.json"
    require(batch_manifest.is_file() and not batch_manifest.is_symlink(),
            "Factorial isolation needs sealed new binding batch")
    freshness.verify_mini_receipt(
        Path(base_raw["seed_freshness_receipt_path"]), recheck=True,
        current_batch=batch,
        current_batch_manifest_sha256=sha(batch_manifest.read_bytes()))
    require(EVIDENCE_ROOT.resolve(strict=False).is_relative_to(
                qualify.STUDY_LOCAL.resolve(strict=True)),
            "Factorial isolation evidence escapes private Research5")
    EVIDENCE_ROOT.mkdir(parents=True, exist_ok=True)
    require(not EVIDENCE_ROOT.is_symlink(),
            "Factorial isolation evidence root symlink")
    folder = attempt_dir(attempt_id)
    folder.mkdir(exist_ok=False)
    attempt = {"schema": ATTEMPT_SCHEMA, "attempt_id": attempt_id,
               "profile_id": factorial.PROFILE_ID,
               "game_protocol_sha256": factorial.PROTOCOL_SHA256,
               "isolation_protocol_sha256": SPEC_SHA256,
               "reviewed_retry_reason": reason}
    with (folder / "ATTEMPT.json").open("xb") as stream:
        stream.write(game_case.json_bytes(attempt))
    watchdog_hashes = {}
    for role in ROLES:
        source = base_binding_path if role != "adapter" else adapter_binding_path
        output = folder / (role + ".json")
        guard = game_memory_watchdog.launch_guarded_isolation(
            source, role=role, output=output, attempt_id=attempt_id,
            script=Path(__file__), memory_dir=folder / "_watchdog",
            policy_profile="factorial")
        require(guard["status"] == "child_exited"
                and guard["exit_code"] == 0 and output.is_file(),
                "Factorial isolation child did not complete under memory guard")
        watchdog_hashes[role] = guard["watchdog_receipt_sha256"]
    tuned_binding = json.loads(private_file(adapter_binding_path).read_bytes())
    selection = qualify.regular_file(Path(tuned_binding["adapter"]["selection_path"]))
    probes = {role: json.loads((folder / (role + ".json")).read_bytes())
              for role in ROLES}
    receipt = verify_probes(probes,
        base_binding_sha256=base.binding_sha256,
        adapter_binding_sha256=tuned.binding_sha256,
        adapter_sha256=tuned.adapter_sha256,
        selection_sha256=qualify.sha256(selection))
    receipt.update(probe_sha256={role: sha((folder / (role + ".json")).read_bytes())
                                for role in ROLES},
                   watchdog_receipt_sha256=watchdog_hashes,
                   attempt_id=attempt_id,
                   attempt_manifest_sha256=sha((folder / "ATTEMPT.json").read_bytes()))
    with (folder / "RECEIPT.json").open("xb") as stream:
        stream.write(game_case.json_bytes(receipt))
    return receipt


def run_three(base_binding_path: Path, adapter_binding_path: Path,
              *, attempt_id: str, reviewed_retry_reason: str | None = None) -> dict:
    with owner.claim("factorial_isolation"):
        return _run_three_claimed(base_binding_path, adapter_binding_path,
                                  attempt_id=attempt_id,
                                  reviewed_retry_reason=reviewed_retry_reason)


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
            require(args.binding is not None and args.output is not None,
                    "Factorial isolation child needs binding and output")
            result = run_probe(args.child, args.binding, args.output,
                               attempt_id=args.attempt_id)
        elif args.run:
            require(args.base_binding is not None and args.adapter_binding is not None,
                    "Factorial isolation run needs both neutral bindings")
            result = run_three(args.base_binding, args.adapter_binding,
                attempt_id=args.attempt_id,
                reviewed_retry_reason=args.reviewed_retry_reason)
        else:
            result = {"schema": RECEIPT_SCHEMA, "status": "plan_only_no_model_call",
                      "profile_id": factorial.PROFILE_ID,
                      "fixed_prompt": spec()["fixed_prompt"],
                      "roles": list(ROLES), "evidence_root": str(EVIDENCE_ROOT)}
        print(json.dumps({key: value for key, value in result.items()
                          if key not in {"generated_token_ids", "logits_float32"}},
                         ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
