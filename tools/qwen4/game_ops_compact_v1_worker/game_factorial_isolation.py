"""Private one-PID diagnostic probe for held-out base/old/compact isolation."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import game_case
import game_inference
import game_ops_compact_v1_eval_inference as inference
import game_ops_compact_v1_eval_protocol as profile
import qualify


SCHEMA = "research5.qwen4-game-ops-compact-v1-isolation-probe.v1"
ROLES = frozenset({"base_first", "adapter", "base_second"})


def run_probe(role: str, binding_path: Path, output: Path,
              attempt_id: str) -> dict:
    if role not in ROLES or attempt_id != "attempt_0001":
        raise ValueError("Unknown held-out isolation role or attempt")
    _, parent, system = profile.load()
    game_case.imported_source_hashes()
    binding = game_case._private_binding(binding_path)
    verified = inference.validate_binding(binding)
    if verified.world_seed != profile.SEEDS[0] or (
            role in {"base_first", "base_second"} and verified.arm != "qwen4_base"
            or role == "adapter" and verified.arm == "qwen4_base"):
        raise ValueError("Isolation role does not match first-seed binding")
    target = output.resolve(strict=False)
    if (target.name != role + ".json" or target.parent.name != attempt_id
            or not target.parent.is_relative_to(
                game_case.LOCAL_ROOT.resolve(strict=True))
            or target.exists() or target.is_symlink()):
        raise ValueError("Held-out isolation output path is unsafe")
    episode = game_case.native_episode(
        verified.world_seed, parent["world"]["task_instruction"])
    user_prompt = episode.prompt()
    if (episode.episode.plan_sha256 !=
            profile.WORLD_PLAN_SHA256[verified.world_seed]
            or game_case.sha(user_prompt.encode()) != profile.FIRST_USER_SHA256):
        raise ValueError("Isolation native first prompt differs")
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": user_prompt}]
    session = inference.open_case(binding)
    try:
        mx = session.inner.backend.mx
        ids = session.inner.tokenizer.apply_chat_template(
            messages, **game_inference.TEMPLATE_OPTIONS)
        if (not isinstance(ids, list) or not ids
                or ids[-1] != game_inference.game_response.OPEN_THINK):
            raise ValueError("Isolation Qwen4 template prefix differs")
        prefix = mx.array(ids, dtype=mx.int32)[None, :]
        logits = qualify.model_logits(session.inner.model, prefix)[0, -1, :].astype(mx.float32)
        mx.eval(logits)
        values = logits.tolist()
        if (not isinstance(values, list) or len(values) <= 1000
                or any(type(item) not in (int, float)
                       or not math.isfinite(item) for item in values)):
            raise ValueError("Isolation fixed-token logits are missing or nonfinite")
        generated = session.generate(messages, 0)
        if (generated.get("status") != "action"
                or generated.get("prompt_ids") != ids
                or generated.get("case_id") != verified.case_id
                or generated.get("profile_id") != profile.PROFILE_ID
                or generated.get("condition") != "replica_identity_icl"
                or generated.get("system_instruction_sha256") !=
                    profile.SYSTEM_SHA256
                or generated.get("adapter_sha256") !=
                    verified.adapter_sha256
                or generated.get("finish_reason") != "stop"
                or generated.get("metrics", {}).get("model_called") is not True):
            raise ValueError("Isolation generation did not complete under exact profile")
        row = {"schema": SCHEMA, "status": "complete",
               "profile_id": profile.PROFILE_ID,
               "protocol_sha256": profile.PROTOCOL_SHA256,
               "role": role, "arm": verified.arm,
               "case_id": verified.case_id,
               "pid": os.getpid(),
               "binding_sha256": verified.binding_sha256,
               "model_identity_sha256": verified.identity_manifest_sha256,
               "tokenizer_manifest_sha256": verified.tokenizer_manifest_sha256,
               "adapter_sha256": verified.adapter_sha256,
               "prompt_messages_sha256": game_case.sha(game_case.json_bytes(messages)),
               "prompt_ids_sha256": generated["prompt_ids_sha256"],
               "prompt_tokens": len(ids),
               "generated_token_ids": generated["generated_token_ids"],
               "logits_float32": values,
               "metrics": generated["metrics"]}
        with target.open("xb") as stream:
            stream.write(game_case.json_bytes(row))
        return {"status": "probe_complete", "role": role,
                "arm": verified.arm, "sha256": game_case.sha(target.read_bytes())}
    finally:
        session.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", choices=sorted(ROLES), required=True)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attempt-id", required=True)
    args = parser.parse_args()
    try:
        result = run_probe(args.child, args.binding, args.output,
                           args.attempt_id)
        print(json.dumps(result))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
