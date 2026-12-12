"""Pinned one-process-per-case Qwen4 inference boundary for the R5 Game.

The future Game driver starts a fresh Python process for each arm and seed,
opens one CaseSession, and reuses it only for that case's sequential decisions.
This module does not import or execute the Research4 simulator. All returned
prompt IDs, raw tokens, and thinking text are private Research5 evidence.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Iterable, Mapping

import game_response
import game_factorial_protocol as factorial
import game_factorial_model_owner as factorial_owner
import game_factorial_seed_freshness as freshness
import qualify


SCHEMA = "research5.qwen4-game-inference-binding.v1"
FACTORIAL_SCHEMA = "research5.qwen4-game-inference-binding.v2"
PROTOCOL_PATH = qualify.ROOT / "protocol/qwen4_game_comparison_v1.yaml"
PROTOCOL_SHA256 = "227fca2257f0f25cb309f1cadf650e7805162bee46379867caab735eaf6be81d"
BASE_IDENTITY_SHA256 = "84ddbdc5f3e8e3f83aced47f26231ec6b9e7b6df18d3c05adbf69277480a1d38"
TOKENIZER_MANIFEST_SHA256 = "9769257fbd1551b3fcb1544dfcd7135d8126675cadbb8d62dc34fc009239e5f4"
MLX_GENERATE_SHA256 = "b5dda7d63c5f2316695885ca1359968f2a0e33dec171f9e0e0e329665404df27"
MLX_SAMPLER_SHA256 = "84ca81bf2a429e16a8e3f5d716b39d92b3e70b3bc3438ba963dfbd3a0e5d4e4c"
NATIVE_CONTEXT = 32768
MAX_GENERATED = 8192
SAMPLING_SEED = 20261206
PREFILL_STEP_SIZE = 2048
GENERATION = {
    "temperature": 0, "top_k": 1, "top_p": 1, "min_p": 0,
    "sampling_seed": SAMPLING_SEED,
    "max_context_tokens_including_generation": NATIVE_CONTEXT,
    "max_generated_tokens_per_decision": MAX_GENERATED,
    "thinking": "enabled", "reasoning_effort": "low",
}
TEMPLATE_OPTIONS = {
    "add_generation_prompt": True, "tokenize": True, "return_dict": False,
    "truncation": False, "enable_thinking": True,
    "reasoning_effort": "low", "preserve_thinking": True,
}
CASE_ID = re.compile(
    r"^company_world_long_horizon_v1/high_reward/hours48/"
    r"(qwen4_base|qwen4_r5_adapter)/(202612060[123])$"
)
_CASE_CLAIMED = False


class InferenceGateError(RuntimeError):
    """A case identity, sampler, context, or isolation gate did not pass."""


@dataclass(frozen=True, slots=True)
class VerifiedBinding:
    case_id: str
    arm: str
    world_seed: int
    model_dir: Path
    identity_manifest: Path
    patch_file: Path
    tokenizer_manifest: Path
    lease_file: Path
    adapter_dir: Path | None
    adapter_sha256: str | None
    protocol_sha256: str
    identity_manifest_sha256: str
    tokenizer_manifest_sha256: str
    binding_sha256: str
    profile_id: str | None = None
    condition: str | None = None
    system_instruction_sha256: str | None = None
    seed_freshness_receipt_path: Path | None = None
    seed_freshness_receipt_sha256: str | None = None


def _path(value: Any, label: str, *, directory: bool = False) -> Path:
    if not isinstance(value, str) or not value:
        raise InferenceGateError(f"{label} must be a local path")
    path = qualify.within_local(Path(value))
    if directory:
        if not path.is_dir():
            raise InferenceGateError(f"{label} must be a directory")
    else:
        qualify.regular_file(path)
    return path


def _sha(path: Path) -> str:
    return qualify.sha256(qualify.regular_file(path))


def _binding_hash(binding: Mapping[str, Any]) -> str:
    try:
        raw = json.dumps(binding, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise InferenceGateError("Binding is not canonical JSON") from exc
    return hashlib.sha256(raw).hexdigest()


def _verify_generation(value: Any) -> None:
    if not isinstance(value, dict) or set(value) != set(GENERATION):
        raise InferenceGateError("Game generation settings differ from frozen protocol")
    for name, expected in GENERATION.items():
        if type(value[name]) is not type(expected) or value[name] != expected:
            raise InferenceGateError(f"Game generation setting differs: {name}")


def _verify_tokenizer(model_dir: Path, manifest_path: Path) -> None:
    if _sha(manifest_path) != TOKENIZER_MANIFEST_SHA256:
        raise InferenceGateError("Paired Unsloth tokenizer manifest differs")
    manifest = qualify.json_file(manifest_path)
    if (manifest.get("schema"), manifest.get("kind"), manifest.get("repo"),
            manifest.get("revision")) != (
                "research5.qwen4-tokenizer-source.v1", "unsloth_mlx_compat",
                qualify.MODEL_ID, "f8a506500fc92edbc677b9155bf561745b85d942"):
        raise InferenceGateError("Paired tokenizer identity differs")
    files = manifest.get("files_sha256")
    if not isinstance(files, dict) or files.get("chat_template.jinja") != game_response.TEMPLATE_SHA256:
        raise InferenceGateError("Qwen4 chat-template source differs")
    for name, expected in files.items():
        if Path(name).name != name or not isinstance(expected, str) or \
                not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise InferenceGateError("Unsafe tokenizer source inventory")
        if _sha(model_dir / name) != expected:
            raise InferenceGateError(f"Loaded tokenizer source differs: {name}")


def _verify_adapter(adapter: Any, identity_sha: str) -> tuple[Path, str]:
    if not isinstance(adapter, dict) or set(adapter) != {
            "adapter_dir", "candidate_path", "selection_path", "winner_verified_path"}:
        raise InferenceGateError("Adapter arm needs selected candidate and reload receipts")
    directory = _path(adapter["adapter_dir"], "adapter_dir", directory=True)
    tensor = _path(str(directory / "adapters.safetensors"), "adapter weights")
    config = _path(str(directory / "adapter_config.json"), "adapter config")
    candidate_path = _path(adapter["candidate_path"], "candidate_path")
    selection_path = _path(adapter["selection_path"], "selection_path")
    verified_path = _path(adapter["winner_verified_path"], "winner_verified_path")
    candidate = qualify.json_file(candidate_path)
    selection = qualify.json_file(selection_path)
    verified = qualify.json_file(verified_path)
    tensor_sha = _sha(tensor)
    if (candidate.get("status"), candidate.get("adapter_sha256"),
            candidate.get("adapter_config_sha256")) != (
                "complete", tensor_sha, _sha(config)) or \
            Path(candidate.get("adapter_path", "")).resolve() != tensor:
        raise InferenceGateError("Candidate adapter bytes or path differ")
    winner = selection.get("winner")
    if not isinstance(winner, dict) or (
            selection.get("schema"), selection.get("selected_checkpoint_frozen"),
            selection.get("winner_reload_required_before_use"),
            selection.get("identity_manifest_sha256")) != (
                "research5.qwen4-supervised-selection.v1", True, True, identity_sha):
        raise InferenceGateError("Selected adapter protocol differs")
    if (winner.get("rank"), winner.get("epoch"), winner.get("adapter_sha256"),
            Path(winner.get("adapter_path", "")).resolve()) != (
                candidate.get("rank"), candidate.get("epoch"), tensor_sha, tensor):
        raise InferenceGateError("Selected candidate and adapter differ")
    if (verified.get("schema"), verified.get("status"),
            verified.get("selection_sha256"), verified.get("candidate_sha256"),
            verified.get("adapter_sha256"), verified.get("optimizer_updates")) != (
                "research5.qwen4-hpo-winner-reload.v1", "verified",
                _sha(selection_path), _sha(candidate_path), tensor_sha, 0):
        raise InferenceGateError("Winner reload receipt does not bind this checkpoint")
    if verified.get("adapter_tensor_max_abs") != 0 or \
            verified.get("fixed_token_logit_max_abs", float("inf")) > 1e-3 or \
            verified.get("development_parity", {}).get("dev_rows_replayed") != 36:
        raise InferenceGateError("Winner reload parity did not pass")
    return directory, tensor_sha


def validate_binding(binding: Mapping[str, Any]) -> VerifiedBinding:
    """Validate one case without loading model weights or importing MLX."""
    if not isinstance(binding, Mapping):
        raise InferenceGateError("Unknown R5 Game inference binding")
    profile_id = binding.get("profile_id")
    if profile_id is None:
        if (binding.get("schema") != SCHEMA
                or "condition" in binding or "system_instruction_sha256" in binding
                or "seed_freshness_receipt_path" in binding
                or "seed_freshness_receipt_sha256" in binding):
            raise InferenceGateError("Unknown neutral Game inference binding")
        match = CASE_ID.fullmatch(str(binding.get("case_id", "")))
        if match is None or match.group(1) != binding.get("arm"):
            raise InferenceGateError("Game case ID/arm is outside the frozen cohort")
        arm, seed, condition = match.group(1), int(match.group(2)), None
        protocol_sha = PROTOCOL_SHA256
        system_sha = None
        seed_receipt = seed_receipt_sha = None
        if binding.get("protocol_sha256") != PROTOCOL_SHA256 or \
                _sha(PROTOCOL_PATH) != PROTOCOL_SHA256:
            raise InferenceGateError("Tracked R5 Game protocol bytes differ")
    elif profile_id == factorial.PROFILE_ID:
        if binding.get("schema") != FACTORIAL_SCHEMA:
            raise InferenceGateError("Factorial Game binding schema differs")
        match = factorial.CASE_ID.fullmatch(str(binding.get("case_id", "")))
        if match is None:
            raise InferenceGateError("Factorial Game case ID is outside fresh cohort")
        condition, arm, seed = match.group(1), match.group(2), int(match.group(3))
        if (binding.get("arm") != arm or binding.get("condition") != condition
                or binding.get("system_instruction_sha256") !=
                    factorial.SYSTEM_SHA256[condition]
                or binding.get("protocol_sha256") != factorial.PROTOCOL_SHA256):
            raise InferenceGateError("Factorial Game condition or protocol identity differs")
        factorial.load()
        protocol_sha = factorial.PROTOCOL_SHA256
        system_sha = factorial.SYSTEM_SHA256[condition]
        seed_receipt = _path(binding.get("seed_freshness_receipt_path"),
                             "seed_freshness_receipt_path")
        seed_receipt_sha = binding.get("seed_freshness_receipt_sha256")
        if (not isinstance(seed_receipt_sha, str)
                or not re.fullmatch(r"[0-9a-f]{64}", seed_receipt_sha)
                or _sha(seed_receipt) != seed_receipt_sha):
            raise InferenceGateError("Factorial seed freshness receipt SHA differs")
        seed_proof = freshness.verify_mini_receipt(seed_receipt, recheck=False)
        if (seed_proof.get("profile_id") != factorial.PROFILE_ID
                or seed_proof.get("protocol_sha256") != factorial.PROTOCOL_SHA256
                or seed_proof.get("target_seeds") != list(factorial.SEEDS)):
            raise InferenceGateError("Factorial seed freshness identity differs")
    else:
        raise InferenceGateError("Unknown Game inference profile")
    _verify_generation(binding.get("generation"))
    model_dir = _path(binding.get("model_dir"), "model_dir", directory=True)
    identity_manifest = _path(binding.get("identity_manifest"), "identity_manifest")
    patch_file = _path(binding.get("patch_file"), "patch_file")
    tokenizer_manifest = _path(binding.get("tokenizer_manifest"), "tokenizer_manifest")
    lease_file = _path(binding.get("lease_file"), "lease_file")
    if _sha(identity_manifest) != BASE_IDENTITY_SHA256:
        raise InferenceGateError("Qwen4 base identity manifest differs from frozen R5 checkpoint")
    identity = qualify.validate_identity(identity_manifest, model_dir, patch_file)
    if identity["revision"] != "f8a506500fc92edbc677b9155bf561745b85d942":
        raise InferenceGateError("Qwen4 base revision differs")
    _verify_tokenizer(model_dir, tokenizer_manifest)
    if arm == "qwen4_base":
        if binding.get("adapter") is not None:
            raise InferenceGateError("Base arm cannot load an adapter")
        adapter_dir = adapter_sha = None
    else:
        adapter_dir, adapter_sha = _verify_adapter(
            binding.get("adapter"), BASE_IDENTITY_SHA256)
    return VerifiedBinding(
        case_id=match.group(0), arm=arm, world_seed=seed,
        model_dir=model_dir, identity_manifest=identity_manifest,
        patch_file=patch_file, tokenizer_manifest=tokenizer_manifest,
        lease_file=lease_file, adapter_dir=adapter_dir,
        adapter_sha256=adapter_sha, protocol_sha256=protocol_sha,
        identity_manifest_sha256=BASE_IDENTITY_SHA256,
        tokenizer_manifest_sha256=TOKENIZER_MANIFEST_SHA256,
        binding_sha256=_binding_hash(binding), profile_id=profile_id,
        condition=condition, system_instruction_sha256=system_sha,
        seed_freshness_receipt_path=seed_receipt,
        seed_freshness_receipt_sha256=seed_receipt_sha)


def _check_access(binding: VerifiedBinding) -> None:
    if binding.profile_id:
        factorial_owner.verify_for_child()
        if (binding.seed_freshness_receipt_path is None
                or _sha(binding.seed_freshness_receipt_path) !=
                    binding.seed_freshness_receipt_sha256):
            raise InferenceGateError("Factorial seed freshness receipt changed")
        freshness.verify_mini_receipt(binding.seed_freshness_receipt_path,
                                      recheck=False)
    qualify.check_lease(binding.lease_file, binding.model_dir,
        owner="qwen4-game-factorial" if binding.profile_id else "qwen4-game")
    qualify.check_foreign_workloads()


def _runtime_source_file(module, expected: str) -> None:
    source = qualify.regular_file(qualify.within_local(Path(module.__file__)))
    if _sha(source) != expected:
        raise InferenceGateError(f"Pinned MLX Game inference source differs: {source.name}")


class MLXBackend:
    """Imports the pinned local runtime only when a verified case opens."""

    def __init__(self):
        self.mx = None
        self.stream_generate = None
        self.make_sampler = None
        self.runtime_info = None

    def load(self, binding: VerifiedBinding):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        qualify.install_patch(binding.patch_file)
        import mlx.core as mx
        import mlx_lm
        from mlx.utils import tree_flatten

        generate_module = importlib.import_module("mlx_lm.generate")
        sampler_module = importlib.import_module("mlx_lm.sample_utils")
        lora_runtime = qualify.inspect_lora_runtime()
        _runtime_source_file(generate_module, MLX_GENERATE_SHA256)
        _runtime_source_file(sampler_module, MLX_SAMPLER_SHA256)
        self.runtime_info = {
            "backend": "pinned_mlx_lm", "mlx": importlib.metadata.version("mlx"),
            "mlx_lm": importlib.metadata.version("mlx-lm"),
            "lora_runtime": lora_runtime,
            "generate_py_sha256": MLX_GENERATE_SHA256,
            "sample_utils_py_sha256": MLX_SAMPLER_SHA256,
        }
        model, tokenizer = mlx_lm.load(
            str(binding.model_dir),
            **({"adapter_path": str(binding.adapter_dir)}
               if binding.adapter_dir is not None else {}), lazy=False)
        model.eval()
        if not callable(getattr(tokenizer, "apply_chat_template", None)) or \
                not callable(getattr(tokenizer, "decode", None)) or \
                tokenizer.eos_token_id != game_response.ASSISTANT_END:
            raise InferenceGateError("Loaded Qwen4 tokenizer template/EOS differs")
        lora = {name: value for name, value in tree_flatten(model.parameters())
                if name.endswith((".lora_a", ".lora_b"))}
        if binding.adapter_dir is None:
            if lora:
                raise InferenceGateError("Base arm unexpectedly has LoRA weights")
        else:
            saved = mx.load(str(binding.adapter_dir / "adapters.safetensors"))
            if set(saved) != set(lora) or any(
                    saved[name].shape != value.shape or
                    not bool(mx.all(saved[name] == value).item())
                    for name, value in lora.items()):
                raise InferenceGateError("Loaded Game adapter differs from verified checkpoint")
        self.mx = mx
        self.stream_generate = generate_module.stream_generate
        self.make_sampler = sampler_module.make_sampler
        return model, tokenizer

    def seed(self, seed: int) -> None:
        self.mx.random.seed(seed)

    def stream(self, model, tokenizer, prompt_ids: list[int]):
        sampler = self.make_sampler(temp=0, top_k=1, top_p=1, min_p=0)
        return self.stream_generate(
            model, tokenizer, prompt_ids, max_tokens=MAX_GENERATED,
            sampler=sampler, logits_processors=None, draft_model=None,
            max_kv_size=None, prefill_step_size=PREFILL_STEP_SIZE,
            kv_bits=None)

    def close(self, model, tokenizer) -> None:
        del model, tokenizer
        gc.collect()
        if self.mx is not None:
            self.mx.clear_cache()


class _StreamMetrics:
    def __init__(self, prompt_tokens: int, started: float):
        self.prompt_tokens = prompt_tokens
        self.started = started
        self.first: float | None = None
        self.last: float | None = None
        self.tokens: list[int] = []
        self.terminal = None
        self.prompt_tps = self.generation_tps = self.peak_memory_gb = None

    def observe(self, record, now: float) -> None:
        token = getattr(record, "token", None)
        finish = getattr(record, "finish_reason", None)
        count = getattr(record, "generation_tokens", None)
        prompt_count = getattr(record, "prompt_tokens", None)
        prompt_tps = getattr(record, "prompt_tps", None)
        generation_tps = getattr(record, "generation_tps", None)
        peak_memory = getattr(record, "peak_memory", None)
        if (type(token) is not int or type(count) is not int or
                count != len(self.tokens) + 1 or prompt_count != self.prompt_tokens or
                finish not in (None, "stop", "length") or self.terminal is not None or
                getattr(record, "from_draft", False) is not False or
                any(not isinstance(value, (int, float)) or isinstance(value, bool) or
                    not math.isfinite(value) or value <= 0
                    for value in (prompt_tps, generation_tps)) or
                not isinstance(peak_memory, (int, float)) or
                not math.isfinite(peak_memory) or peak_memory < 0):
            raise InferenceGateError("MLX stream token/count/finish accounting differs")
        self.tokens.append(token)
        if self.first is None:
            self.first = now
        self.last = now
        if finish is not None:
            self.terminal = finish
        self.prompt_tps = prompt_tps
        self.generation_tps = generation_tps
        self.peak_memory_gb = peak_memory

    def finish(self, now: float) -> dict:
        def positive(value):
            return (float(value) if isinstance(value, (int, float)) and
                    not isinstance(value, bool) and math.isfinite(value) and value > 0
                    else None)

        elapsed = max(0.0, now - self.started)
        prefill = max(0.0, self.first - self.started) if self.first is not None else None
        decode = max(0.0, now - self.first) if self.first is not None else None
        return {"prompt_tokens": self.prompt_tokens,
                "generated_tokens_including_stop": len(self.tokens),
                "prefill_and_first_token_seconds": prefill,
                "decode_and_finalize_seconds": decode,
                "request_wall_seconds": elapsed,
                "official_prompt_tps": positive(self.prompt_tps),
                "official_generation_tps": positive(self.generation_tps),
                "official_peak_memory_gb": positive(self.peak_memory_gb),
                "finish_reason": self.terminal}


class CaseSession:
    """One loaded base (and optional adapter) inside exactly one case PID."""

    def __init__(self, binding: VerifiedBinding, backend, model, tokenizer,
                 load_seconds: float, access_check: Callable[[], None], host: dict):
        self.binding = binding
        self.backend = backend
        self.model = model
        self.tokenizer = tokenizer
        self.load_seconds = load_seconds
        self.access_check = access_check
        self.host = host
        self.runtime_info = getattr(backend, "runtime_info", None) or {
            "backend": "injected_test_backend"}
        self.next_turn = 0
        self.closed = False
        self.incomplete = False
        self.pid = os.getpid()

    def generate(self, messages: list[dict], turn_index: int) -> dict:
        if self.closed or self.incomplete or os.getpid() != self.pid:
            raise InferenceGateError("This Game case session is closed or crossed a process")
        if type(turn_index) is not int or turn_index != self.next_turn or turn_index >= 256:
            raise InferenceGateError("Game decision index differs from one-case sequence")
        if (not isinstance(messages, list) or len(messages) < 2 or
                not all(isinstance(item, dict) and item.get("role") in
                        ("system", "user", "assistant", "tool") and
                        isinstance(item.get("content"), str) for item in messages) or
                messages[0]["role"] != "system" or
                messages[-1]["role"] not in ("user", "tool")):
            raise InferenceGateError("Game conversation messages differ from native turn format")
        if self.binding.profile_id == factorial.PROFILE_ID:
            if (len(messages) != 2 or messages[1]["role"] != "user"
                    or hashlib.sha256(messages[0]["content"].encode()).hexdigest()
                    != self.binding.system_instruction_sha256):
                raise InferenceGateError("Factorial Game system instruction differs before model call")
        request_started = time.perf_counter()
        self.access_check()
        self.backend.seed(SAMPLING_SEED)
        prompt_ids = self.tokenizer.apply_chat_template(messages, **TEMPLATE_OPTIONS)
        if (not isinstance(prompt_ids, list) or not prompt_ids or
                any(type(token) is not int or token < 0 for token in prompt_ids) or
                prompt_ids[-1] != game_response.OPEN_THINK):
            raise InferenceGateError("Pinned Qwen4 Game prompt/template IDs differ")
        tokenization_seconds = max(0.0, time.perf_counter() - request_started)
        self.next_turn += 1
        prompt_sha = hashlib.sha256(json.dumps(prompt_ids, separators=(",", ":")).encode()).hexdigest()
        common = {"schema": ("research5.qwen4-game-inference-request.v2"
                             if self.binding.profile_id else
                             "research5.qwen4-game-inference-request.v1"),
                  "case_id": self.binding.case_id, "arm": self.binding.arm,
                  "turn_index": turn_index, "pid": self.pid,
                  "binding_sha256": self.binding.binding_sha256,
                  "protocol_sha256": self.binding.protocol_sha256,
                  "model_identity_sha256": self.binding.identity_manifest_sha256,
                  "adapter_sha256": self.binding.adapter_sha256,
                  "tokenizer_manifest_sha256": self.binding.tokenizer_manifest_sha256,
                  "runtime": self.runtime_info, "host": self.host,
                  "sampler": dict(GENERATION), "prefill_step_size": PREFILL_STEP_SIZE,
                  "kv_bits": None, "max_kv_size": None, "draft_model": None,
                  "prompt_ids": prompt_ids, "prompt_ids_sha256": prompt_sha,
                  "load_seconds_for_case": self.load_seconds}
        if self.binding.profile_id:
            common.update(profile_id=self.binding.profile_id,
                          condition=self.binding.condition,
                          system_instruction_sha256=self.binding.system_instruction_sha256,
                          seed_freshness_receipt_sha256=
                              self.binding.seed_freshness_receipt_sha256)
        if len(prompt_ids) + MAX_GENERATED > NATIVE_CONTEXT:
            self.incomplete = True
            return {**common, "status": "technical_incomplete",
                    "incomplete_reason": "context_overflow", "action_text": None,
                    "private_thinking": None, "public_rationale": None,
                    "generated_token_ids": [], "finish_reason": None,
                    "metrics": {"prompt_tokens": len(prompt_ids),
                                "generated_tokens_including_stop": 0,
                                "tokenization_seconds": tokenization_seconds,
                                "total_request_seconds": max(0.0, time.perf_counter() - request_started),
                                "model_called": False}}
        started = time.perf_counter()
        metrics = _StreamMetrics(len(prompt_ids), started)

        def observed() -> Iterable[object]:
            stream = self.backend.stream(self.model, self.tokenizer, prompt_ids)
            try:
                for record in stream:
                    if len(metrics.tokens) % 64 == 0:
                        self.access_check()
                    metrics.observe(record, time.perf_counter())
                    yield record  # exact MLX record, never retain its logprob vector
            finally:
                if callable(getattr(stream, "close", None)):
                    stream.close()

        try:
            boundary = game_response.parse_stream(
                observed(), prompt_ids=prompt_ids,
                decode=lambda ids: self.tokenizer.decode(
                    ids, skip_special_tokens=False),
                max_generated_tokens=MAX_GENERATED)
            if tuple(metrics.tokens) != boundary.generated_token_ids:
                raise InferenceGateError("Parser and MLX stream token IDs differ")
            result = asdict(boundary)
            result["generated_token_ids"] = list(boundary.generated_token_ids)
        except Exception as exc:
            result = {"status": "technical_incomplete", "action_text": None,
                      "private_thinking": None, "public_rationale": None,
                      "incomplete_reason": f"model_or_transport_error:{type(exc).__name__}",
                      "generated_token_ids": list(metrics.tokens),
                      "finish_reason": metrics.terminal,
                      "technical_error": str(exc)}
        try:
            self.access_check()
        except Exception as exc:
            result = {"status": "technical_incomplete", "action_text": None,
                      "private_thinking": None, "public_rationale": None,
                      "incomplete_reason": f"lease_or_foreign_workload:{type(exc).__name__}",
                      "generated_token_ids": list(metrics.tokens),
                      "finish_reason": metrics.terminal,
                      "technical_error": str(exc)}
        if result["status"] != "action":
            self.incomplete = True
        ended = time.perf_counter()
        return {**common, **result, "metrics": {
            **metrics.finish(ended),
            "tokenization_seconds": tokenization_seconds,
            "total_request_seconds": max(0.0, ended - request_started),
            "model_called": True}}

    def close(self) -> None:
        if not self.closed:
            self.backend.close(self.model, self.tokenizer)
            self.model = self.tokenizer = None
            self.closed = True


def open_case(binding: Mapping[str, Any], *, backend=None) -> CaseSession:
    """Claim this PID for one case; a second open requires a new process."""
    global _CASE_CLAIMED
    if _CASE_CLAIMED:
        raise InferenceGateError("A Game case already used this inference process")
    _CASE_CLAIMED = True
    verified = validate_binding(binding)
    host = qualify.host_check()
    _check_access(verified)
    backend = backend if backend is not None else MLXBackend()
    started = time.perf_counter()
    model, tokenizer = backend.load(verified)
    _check_access(verified)
    return CaseSession(verified, backend, model, tokenizer,
                       time.perf_counter() - started,
                       lambda: _check_access(verified), host)
