"""One-case Qwen3.8 loopback endpoint for a NEW 64 GiB Mac Mini protocol.

This source does not impersonate the frozen 2026-11 endpoint. A future Game
must freeze this source hash, its exact plan and a private endpoint spec before
using it. --validate-spec and --preflight make no model call.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path, PurePosixPath
import re
import socket
import subprocess
import sys
import time

from src.research_paths import fine_tune_root, training_state_root
from src.training import mini_model_lease as mini
from src.training import owned_validation_process as owned
from src.training import qwen38_local as local
from . import adapter_layout


ROOT = fine_tune_root()
STATE = training_state_root()
SOURCE = Path(__file__).resolve()
BASE_ID = "qwen3.8-27b-base"
ADAPTER_ID = "sp-20261120-09-be11cf56"
ADAPTER_SHA256 = "be11cf56634c8dfa3873c98903225506380e4e846297d6ba8d57ecf8a307584f"
ADAPTER_CONFIG_SHA256 = "c66fdc88cf096b708039d647167e990fda295d9dbb988a7034ce9e6ef5a20bb5"
READY_SHA256 = "87e34cae95f79caf8843f7337082cfc91d993e91b50fd23308f983cdce9fe3ee"
CHECKPOINT = STATE / "checkpoints/all64_broader_v2_20261119/sp-20261120-09-be11cf56"
PLAN_HEADER = "X-Research4-Game-Plan-Sha256"
DECISION_HEADER = "X-Research4-Decision-Id"
SHA256 = re.compile(r"[0-9a-f]{64}")
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{7,79}")
SPEC_KEYS = {
    "schema", "run_id", "model_id", "plan_path", "plan_sha256", "source_sha256",
    "token_sha256", "port", "worker_deadline_seconds", "base_manifest_sha256",
    "adapter_sha256", "adapter_config_sha256", "ready_sha256",
}
STOP_GRACE_SECONDS = 3.0


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pairs(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("Duplicate JSON key")
        result[name] = value
    return result


def read_json(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular JSON file")
    result = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_pairs)
    if type(result) is not dict:
        raise ValueError("Expected a JSON object")
    return result


def write_once(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.flush()
        os.fsync(output.fileno())


def append(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        output.flush()
        os.fsync(output.fileno())


def project_file(relative: str) -> Path:
    if type(relative) is not str:
        raise ValueError("Project path must be a string")
    value = PurePosixPath(relative)
    if value.is_absolute() or not value.parts or ".." in value.parts:
        raise ValueError("Project path must be relative and contained")
    path = ROOT.joinpath(*value.parts)
    if not path.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Project path escapes the checkout")
    current = ROOT
    for part in value.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("Symlinked project path requires review")
    return path


def load_spec(path: Path, digest: str) -> tuple[dict, dict]:
    path = path.absolute()
    if (not SHA256.fullmatch(digest) or path.is_symlink() or path.resolve() != path
            or not path.is_relative_to(STATE / "serving/specs") or sha(path) != digest):
        raise ValueError("Exact private Mini endpoint spec required")
    spec = read_json(path)
    if set(spec) != SPEC_KEYS or spec["schema"] != "research4.mini64-case-endpoint.v2":
        raise ValueError("New Mini endpoint spec schema differs")
    if (spec["model_id"] not in (BASE_ID, ADAPTER_ID)
            or not RUN_ID.fullmatch(spec["run_id"])
            or type(spec["port"]) is not int or not 1024 <= spec["port"] <= 65535
            or type(spec["worker_deadline_seconds"]) is not int
            or not 1 <= spec["worker_deadline_seconds"] <= 14400
            or any(not isinstance(spec[key], str) or not SHA256.fullmatch(spec[key])
                   for key in ("plan_sha256", "source_sha256", "token_sha256", "base_manifest_sha256"))
            or spec["source_sha256"] != sha(SOURCE)
            or spec["base_manifest_sha256"] != mini.MODEL_MANIFEST_SHA256):
        raise ValueError("Mini endpoint identity differs")
    if spec["model_id"] == ADAPTER_ID:
        if (spec["adapter_sha256"], spec["adapter_config_sha256"], spec["ready_sha256"]) != (
                ADAPTER_SHA256, ADAPTER_CONFIG_SHA256, READY_SHA256):
            raise ValueError("Selected rank-16 adapter binding differs")
    elif any(spec[key] is not None for key in ("adapter_sha256", "adapter_config_sha256", "ready_sha256")):
        raise ValueError("The base control must not load an adapter")
    plan_path = project_file(spec["plan_path"])
    if not plan_path.resolve().is_relative_to((ROOT / ".local").resolve()):
        raise ValueError("Frozen Game plan must stay in private research state")
    if sha(plan_path) != spec["plan_sha256"]:
        raise ValueError("Frozen Game plan bytes differ")
    plan = read_json(plan_path)
    endpoint = plan["endpoint"]
    if (plan["model_id"] != spec["model_id"]
            or plan["adapter_sha256"] != spec["adapter_sha256"]
            or plan.get("adapter_config_sha256") != spec["adapter_config_sha256"]
            or endpoint["context_tokens"] != 131072
            or endpoint["base_url"] != f"http://127.0.0.1:{spec['port']}"
            or type(endpoint["token_env"]) is not str or not endpoint["token_env"]):
        raise ValueError("Spec differs from the frozen Game plan")
    # The executed SP-Lense plans leave this field null; their adapter and the
    # independent endpoint spec still pin the exact 4-bit base manifest.
    # The adapter-free control plans explicitly carry the manifest digest.
    base_binding = plan.get("base_manifest_sha256")
    if (spec["model_id"] == BASE_ID and base_binding != mini.MODEL_MANIFEST_SHA256
            or spec["model_id"] == ADAPTER_ID
            and base_binding not in (None, mini.MODEL_MANIFEST_SHA256)):
        raise ValueError("Game base-manifest binding differs")
    generation = plan["generation"]
    expected_generation = {
        "seed", "temperature", "top_p", "top_k", "min_p", "repetition_penalty",
        "chat_template_kwargs",
    }
    if set(generation) != expected_generation or generation["chat_template_kwargs"] != {
            "enable_thinking": True, "reasoning_effort": "low"}:
        raise ValueError("Game generation policy differs")
    return spec, plan


def verify_selected_checkpoint() -> dict:
    ready_path = CHECKPOINT / "FREEZE_READY_v1.json"
    if (ready_path.is_symlink() or sha(ready_path) != READY_SHA256
            or sha(CHECKPOINT / "adapters.safetensors") != ADAPTER_SHA256
            or sha(CHECKPOINT / "adapter_config.json") != ADAPTER_CONFIG_SHA256):
        raise ValueError("Selected rank-16 checkpoint bytes differ")
    ready = read_json(ready_path)
    if (ready.get("status"), ready.get("rank"), ready.get("epoch"),
            ready.get("adapter_sha256"), ready.get("config_sha256")) != (
            "READY", 16, 3, ADAPTER_SHA256, ADAPTER_CONFIG_SHA256):
        raise ValueError("Selected rank-16 checkpoint identity differs")
    return ready


def request_tokens(payload: dict, spec: dict, plan: dict, tokenizer) -> tuple[list[int], int]:
    policy = plan["generation"]
    expected = {
        "model", "messages", "stream", "max_tokens", "seed", "temperature",
        "top_p", "top_k", "min_p", "repetition_penalty", "chat_template_kwargs",
    }
    if (type(payload) is not dict or set(payload) != expected
            or payload["model"] != spec["model_id"] or payload["stream"] is not False
            or any(payload[key] != policy[key] for key in policy)):
        raise ValueError("Request differs from frozen generation settings")
    messages = payload["messages"]
    if (type(messages) is not list or len(messages) < 2
            or any(type(row) is not dict or set(row) != {"role", "content"}
                   or type(row["content"]) is not str for row in messages)
            or messages[0]["role"] != "system" or messages[-1]["role"] != "user"
            or any(row["role"] not in ("user", "assistant") for row in messages[1:])):
        raise ValueError("Expected chronological text history")
    ids = list(tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=False,
        truncation=False, **policy["chat_template_kwargs"],
    ))
    remaining = plan["endpoint"]["context_tokens"] - len(ids)
    cap = plan["endpoint"].get("max_output_tokens")
    allowance = min(remaining, cap) if cap is not None else remaining
    if not ids or type(payload["max_tokens"]) is not int or payload["max_tokens"] != allowance or allowance < 1:
        raise ValueError("Request does not match native remaining context")
    return ids, allowance


def _adapter_state(model, ready: dict) -> None:
    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_flatten

    live = {name: param for name, param in tree_flatten(model.parameters())
            if name.endswith((".lora_a", ".lora_b"))}
    expected = adapter_layout.expected_adapter_layout(local.MODEL, 16, 64)
    if len(live) != 992 or set(live) != set(expected):
        raise ValueError("Live rank-16 adapter tensor inventory differs")
    state = hashlib.sha256()
    for name, param in sorted(live.items()):
        if tuple(param.shape) != expected[name] or param.dtype != mx.float32:
            raise ValueError("Live rank-16 adapter layout differs")
        state.update(name.encode())
        state.update(str(tuple(param.shape)).encode())
        state.update(np.array(param).tobytes(order="C"))
    if state.hexdigest() != ready["trainable_state_sha256"]:
        raise ValueError("Live selected adapter bytes differ")


def _load_model(spec: dict):
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_logits_processors, make_sampler
    from mlx.utils import tree_flatten

    info = mx.device_info()
    if (info.get("device_name"), info.get("memory_size"),
            info.get("max_recommended_working_set_size")) != (
            "Apple M5 Pro", 68719476736, 55662788608):
        raise ValueError("Expected qualified 64 GiB Mac Mini")
    mx.set_memory_limit(50096509747)
    ready = verify_selected_checkpoint() if spec["model_id"] == ADAPTER_ID else None
    model, tokenizer = load(
        str(local.MODEL), adapter_path=str(CHECKPOINT) if ready else None,
        trust_remote_code=False,
    )
    model.eval()
    mx.eval(model.parameters())
    if ready:
        _adapter_state(model, ready)
    elif any(part.lower().startswith(("lora_", "adapter_"))
             for name, _ in tree_flatten(model.parameters()) for part in name.split(".")):
        raise ValueError("Base control has a live adapter tensor")
    return mx, model, tokenizer, stream_generate, make_logits_processors, make_sampler


def _worker(spec: dict, plan: dict, run: Path, token: str) -> None:
    owner_path = mini.LEASE / "owner.json"
    owner = read_json(owner_path)
    if (owner.get("run_id"), owner.get("pid"), owner.get("kind")) != (
            spec["run_id"], os.getppid(), "mini64_case_endpoint_v2"):
        raise ValueError("Endpoint worker lacks its exact supervisor")
    local.prepare_local()
    if sha(local.MANIFEST) != mini.MODEL_MANIFEST_SHA256:
        raise ValueError("Base model manifest differs")
    local.verify()
    mx, model, tokenizer, stream_generate, make_logits_processors, make_sampler = _load_model(spec)
    policy = plan["generation"]
    sampler = make_sampler(
        temp=policy["temperature"], top_p=policy["top_p"], top_k=policy["top_k"],
        min_p=policy["min_p"],
    )

    def generate(ids: list[int], allowance: int):
        mx.random.seed(policy["seed"])
        processors = make_logits_processors(repetition_penalty=policy["repetition_penalty"])
        chunks, tokens, finish = [], [], None
        try:
            for chunk in stream_generate(
                model, tokenizer, ids, max_tokens=allowance, sampler=sampler,
                logits_processors=processors, prefill_step_size=512,
            ):
                chunks.append(chunk.text)
                tokens.append(int(chunk.token))
                finish = chunk.finish_reason
        finally:
            mx.clear_cache()
        if finish not in ("stop", "length"):
            raise RuntimeError("Missing terminal generation receipt")
        return "".join(chunks), tokens, finish

    probe_ids = list(tokenizer.apply_chat_template(
        [{"role": "user", "content": "Reply with 2 + 2."}],
        tokenize=True, add_generation_prompt=True, return_dict=False,
        truncation=False, enable_thinking=False,
    ))
    probe_text, probe_tokens, probe_finish = generate(probe_ids, 32)
    if not probe_text or not probe_tokens:
        raise RuntimeError("Mini endpoint boot probe returned no content")
    health = {
        "ready": True,
        "provider": "mini-mlx",
        "model": spec["model_id"],
        "model_id": spec["model_id"],
        "adapter_sha256": spec["adapter_sha256"],
        "base_manifest_sha256": mini.MODEL_MANIFEST_SHA256,
        "source_sha256": spec["source_sha256"],
        "game_plan_sha256": spec["plan_sha256"],
        "game_plan_sha256s": [spec["plan_sha256"]],
        "max_output_tokens": plan["endpoint"].get("max_output_tokens"),
        "run_id": spec["run_id"],
        "pid": os.getpid(),
    }
    write_once(run / "ENDPOINT_QUALIFICATION.json", {
        **health, "probe_generated_tokens": len(probe_tokens),
        "probe_finish_reason": probe_finish,
    })
    seen: set[str] = set()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_json(self, status: int, value: dict) -> None:
            raw = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self.send_json(200, health) if self.path == "/health" else self.send_json(404, {"error": "unknown path"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.send_json(404, {"error": "unknown path"})
            auth = self.headers.get("Authorization", "")
            if not auth.startswith("Bearer ") or not hmac.compare_digest(
                    hashlib.sha256(auth[7:].encode()).hexdigest(), spec["token_sha256"]):
                return self.send_json(403, {"error": "unauthorized"})
            decision = self.headers.get(DECISION_HEADER, "")
            if (self.headers.get(PLAN_HEADER) != spec["plan_sha256"]
                    or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", decision) or decision in seen):
                return self.send_json(409, {"error": "unexpected or duplicate Game request"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 2 * 1024 * 1024:
                    raise ValueError("Request body outside bound")
                self.connection.settimeout(15)
                payload = json.loads(self.rfile.read(size), object_pairs_hook=_pairs)
                ids, allowance = request_tokens(payload, spec, plan, tokenizer)
            except (ValueError, TypeError, TimeoutError, KeyError):
                return self.send_json(400, {"error": "request differs from frozen contract"})
            seen.add(decision)
            body_sha = hashlib.sha256(json.dumps(
                payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
            ).encode("utf-8")).hexdigest()
            tokens_sha = hashlib.sha256(json.dumps(
                ids, separators=(",", ":"),
            ).encode("utf-8")).hexdigest()
            append(run / "REQUESTS.jsonl", {
                "decision_id": decision, "body_sha256": body_sha,
                "prompt_token_sha256": tokens_sha,
                "prompt_tokens": len(ids), "max_new_tokens": allowance,
            })
            try:
                content, tokens, finish = generate(ids, allowance)
            except Exception as exc:
                append(run / "GENERATED.jsonl", {
                    "decision_id": decision, "error_type": type(exc).__name__,
                })
                (run / "STOP").touch(exist_ok=True)
                return self.send_json(500, {"error": "Game generation stopped"})
            append(run / "GENERATED.jsonl", {
                "decision_id": decision, "generated_token_ids": tokens,
                "finish_reason": finish,
            })
            self.connection.settimeout(30)
            self.send_json(200, {
                "model": spec["model_id"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                             "finish_reason": finish}],
                "usage": {"prompt_tokens": len(ids), "completion_tokens": len(tokens),
                          "total_tokens": len(ids) + len(tokens)},
            })

    with HTTPServer(("127.0.0.1", spec["port"]), Handler) as server:
        server.timeout = 0.5
        while not (run / "STOP").exists():
            if os.getppid() != owner["pid"]:
                raise RuntimeError("Endpoint supervisor disappeared")
            server.handle_request()


def _port_free(port: int) -> None:
    with socket.socket() as connection:
        connection.settimeout(1)
        if connection.connect_ex(("127.0.0.1", port)) != errno.ECONNREFUSED:
            raise RuntimeError("Mini endpoint port is occupied or uncertain")


def _preflight(spec: dict) -> dict:
    mini.require_mini()
    mini.require_idle(8 * 1024**3)
    if mini.LEASE.exists():
        raise RuntimeError("Shared Game/training model lease is held")
    if (STATE / "serving/runs" / spec["run_id"]).exists():
        raise RuntimeError("Endpoint run ID was already used")
    _port_free(spec["port"])
    local.verify()
    if spec["model_id"] == ADAPTER_ID:
        verify_selected_checkpoint()
    return {
        "status": "model_free_preflight_passed",
        "runtime": mini.RUNTIME,
        "run_id": spec["run_id"],
        "model_id": spec["model_id"],
        "source_sha256": spec["source_sha256"],
        "plan_sha256": spec["plan_sha256"],
        "model_execution": False,
    }


def _supervise(spec: dict, plan: dict, spec_path: Path, spec_digest: str, token: str) -> dict:
    _preflight(spec)
    owner = {"run_id": spec["run_id"], "pid": os.getpid(),
             "kind": "mini64_case_endpoint_v2"}
    slot = owned.LaunchSlot()
    run = STATE / "serving/runs" / spec["run_id"]
    acquired = False
    cleanup_confirmed = False
    run_created = False
    reason = "worker_exited"
    code = None
    try:
        with owned.defer_termination_signals() as pending:
            mini.acquire(mini.LEASE, owner)
            acquired = True
        if pending:
            raise InterruptedError("Signal deferred through shared Mini lease acquisition")
        run.parent.mkdir(parents=True, exist_ok=True)
        run.mkdir(mode=0o700, exist_ok=False)
        run_created = True
        write_once(run / "SPEC_IDENTITY.json", {
            "spec_sha256": spec_digest, "source_sha256": spec["source_sha256"],
            "plan_sha256": spec["plan_sha256"], "run_id": spec["run_id"],
        })
        command = [
            "/usr/bin/env", "-u", "PYTHONPATH", "-u", "PYTHONHOME",
            "PYTHONNOUSERSITE=1", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1",
            "DO_NOT_TRACK=1", str(mini.INTERPRETER), "-B", "-u",
            "-m", "src.serving.mini_case_endpoint", "--worker",
            "--spec", str(spec_path), "--spec-sha256", spec_digest,
        ]
        with (run / "WORKER.log").open("xb") as log:
            pending = owned.launch(slot, command, stdin=subprocess.DEVNULL,
                                   stdout=log, cwd=ROOT)
            write_once(run / "WORKER_IDENTITY.json", {
                "pid": slot.process.pid, "supervisor_pid": os.getpid(),
                "run_id": spec["run_id"],
            })
            if pending:
                raise InterruptedError("Signal deferred through Mini worker spawn")
            deadline = time.monotonic() + spec["worker_deadline_seconds"]
            while not owned.peek_exited(slot.process.pid):
                if (run / "STOP").exists():
                    reason = "owner_stop"
                    # Let the worker's half-second HTTP loop see STOP and exit
                    # itself before owned.cleanup considers sending SIGTERM.
                    end = time.monotonic() + STOP_GRACE_SECONDS
                    while not owned.peek_exited(slot.process.pid) and time.monotonic() < end:
                        time.sleep(0.05)
                    if not owned.peek_exited(slot.process.pid):
                        reason = "owner_stop_timeout"
                    break
                if time.monotonic() >= deadline:
                    reason = "worker_deadline"
                    break
                time.sleep(0.5)
        code, descendants, deferred = owned.cleanup(slot.process)
        cleanup_confirmed = not descendants and not deferred
        if not cleanup_confirmed:
            raise RuntimeError("Mini endpoint owned-process cleanup is uncertain")
        if reason == "worker_exited" and (run / "STOP").exists():
            reason = "owner_stop"
        if code != 0 or reason != "owner_stop":
            reason = "worker_failed" if code != 0 else reason
            raise RuntimeError("Mini endpoint worker did not close normally")
        return {"reason": reason, "worker_exit_code": code,
                "owned_cleanup_confirmed": True, "lease_released": True}
    finally:
        if slot.process is None:
            cleanup_confirmed = True
        if slot.process is not None and not cleanup_confirmed:
            try:
                _, descendants, deferred = owned.cleanup(slot.process)
                cleanup_confirmed = not descendants and not deferred
            except BaseException:
                cleanup_confirmed = False
        if acquired and cleanup_confirmed:
            mini.release(mini.LEASE, owner)
            acquired = False
        if run_created and not (run / "RELEASE.json").exists():
            write_once(run / "RELEASE.json", {
                "reason": reason, "worker_exit_code": code,
                "owned_cleanup_confirmed": cleanup_confirmed,
                "lease_released": not acquired,
            })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-spec", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--serve", action="store_true")
    mode.add_argument("--worker", action="store_true")
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--spec-sha256", required=True)
    args = parser.parse_args()
    spec, plan = load_spec(args.spec, args.spec_sha256)
    if args.validate_spec:
        print(json.dumps({
            "status": "spec_valid", "model_id": spec["model_id"],
            "plan_sha256": spec["plan_sha256"], "model_execution": False,
        }))
        return
    if args.preflight:
        print(json.dumps(_preflight(spec)))
        return
    mini.require_mini()
    token = os.environ.get(plan["endpoint"]["token_env"])
    if not token or hashlib.sha256(token.encode()).hexdigest() != spec["token_sha256"]:
        raise RuntimeError("Private Mini endpoint token differs")
    run = STATE / "serving/runs" / spec["run_id"]
    if args.worker:
        _worker(spec, plan, run, token)
    else:
        print(json.dumps(_supervise(spec, plan, args.spec.absolute(),
                                    args.spec_sha256, token)))


if __name__ == "__main__":
    main()
