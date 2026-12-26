"""Read-only Qwen4 checkpoint inference for service desk evaluations on the Mini."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import sys

from .core import ModelReply


from .runtime import activate

activate()



def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


class QwenPolicy:
    """Load one verified adapter without writing to the training or promotion store."""

    def __init__(self, selector: str, protocol_sha256: str):
        self.selector = selector
        self.protocol_sha256 = protocol_sha256
        self.lock_bytes: bytes | None = None
        self.lock_path: Path | None = None
        self.backend = self.model = self.tokenizer = None
        self.checkpoint = None
        self.host = None

    def _checkpoint(self) -> dict:
        from promotion import registry
        from .v2.capture import SUPERVISED_SHA
        if self.selector != "seed" or registry.seed()["adapter_sha256"] != SUPERVISED_SHA:
            raise ValueError("Only the December 17 supervised seed is eligible")
        return registry.resolve(registry.seed())

    def _claim(self) -> None:
        import qualify
        import game_memory_watchdog
        from rollouts import schedule
        if sys.platform != "darwin":
            raise RuntimeError("Qwen4 evaluation requires the qualified Mac Mini")
        root = qualify.STUDY_LOCAL.resolve(strict=True)
        lock = schedule.MODEL_LOCK
        if not lock.resolve(strict=False).is_relative_to(root):
            raise RuntimeError("Model lock is outside private Research5 storage")
        if any(os.path.lexists(path) for path in schedule.LEGACY_LOCKS + qualify.FOREIGN_LOCKS):
            raise RuntimeError("Another research model owner is present")
        lock.parent.mkdir(parents=True, exist_ok=True)
        record = {"schema": "research5.service-desk-model-owner.v1",
                  "role": "frozen_evaluation", "pid": os.getpid(),
                  "uid": os.getuid(), "nonce": secrets.token_hex(16),
                  "created_utc": datetime.now(timezone.utc).isoformat(),
                  "protocol_sha256": self.protocol_sha256}
        raw = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode()
        try:
            with lock.open("xb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        except FileExistsError as exc:
            raise RuntimeError("Another Research5 model job owns the Mini") from exc
        self.lock_path, self.lock_bytes = lock, raw
        qualify.check_foreign_workloads()
        game_memory_watchdog.check_r5_model_workloads()
        self.host = game_memory_watchdog.mac_preflight_factorial()

    def __enter__(self):
        import game_inference as gi
        import qualify
        import eval_game
        try:
            self._claim()
            frozen, _, _, _ = eval_game.frozen()
            ck = self._checkpoint()
            model_dir = Path(frozen["model_dir"])
            identity = Path(frozen["identity_manifest"])
            patch = Path(frozen["patch_file"])
            tokenizer_manifest = Path(frozen["tokenizer_manifest"])
            adapter = Path(ck["adapter_path"])
            if (_sha(identity) != gi.BASE_IDENTITY_SHA256
                    or _sha(tokenizer_manifest) != gi.TOKENIZER_MANIFEST_SHA256
                    or _sha(adapter) != ck["adapter_sha256"]):
                raise RuntimeError("Qwen4 model or adapter identity changed")
            qualify.validate_identity(identity, model_dir, patch)
            gi._verify_tokenizer(model_dir, tokenizer_manifest)
            binding = gi.VerifiedBinding(
                case_id="service_desk_eval", arm="frozen_checkpoint", world_seed=0,
                model_dir=model_dir, identity_manifest=identity, patch_file=patch,
                tokenizer_manifest=tokenizer_manifest, lease_file=self.lock_path,
                adapter_dir=adapter.parent, adapter_sha256=ck["adapter_sha256"],
                protocol_sha256=self.protocol_sha256,
                identity_manifest_sha256=gi.BASE_IDENTITY_SHA256,
                tokenizer_manifest_sha256=gi.TOKENIZER_MANIFEST_SHA256,
                binding_sha256=sha256((self.selector + ck["adapter_sha256"]).encode()).hexdigest())
            self.backend = gi.MLXBackend()
            self.model, self.tokenizer = self.backend.load(binding)
            self.checkpoint = {"selector": self.selector,
                               "adapter_sha256": ck["adapter_sha256"],
                               "candidate_sha256": ck["candidate_sha256"],
                               "model_identity_sha256": gi.BASE_IDENTITY_SHA256}
            return self
        except BaseException:
            self._release()
            raise

    def __call__(self, messages: list[dict]) -> ModelReply:
        import game_inference as gi
        import game_response
        if self.model is None or self.lock_path is None or self.lock_bytes is None:
            raise RuntimeError("Qwen4 evaluation model is not open")
        if self.lock_path.read_bytes() != self.lock_bytes:
            raise RuntimeError("Qwen4 evaluation model ownership changed")
        ids = self.tokenizer.apply_chat_template(messages, **gi.TEMPLATE_OPTIONS)
        if (not isinstance(ids, list) or not ids or ids[-1] != game_response.OPEN_THINK
                or len(ids) + 1024 > gi.NATIVE_CONTEXT):
            raise ValueError("Evaluation prompt exceeds the pinned Qwen4 context")
        self.backend.seed(gi.SAMPLING_SEED)
        sampler = self.backend.make_sampler(temp=0, top_k=1, top_p=1, min_p=0)
        stream = self.backend.stream_generate(
            self.model, self.tokenizer, ids, max_tokens=1024,
            sampler=sampler, logits_processors=None, draft_model=None,
            max_kv_size=None, prefill_step_size=gi.PREFILL_STEP_SIZE, kv_bits=None)
        try:
            result = game_response.parse_stream(
                stream, prompt_ids=ids,
                decode=lambda tokens: self.tokenizer.decode(tokens, skip_special_tokens=False))
        finally:
            stream.close()
        if result.status != "action" or result.action_text is None:
            raise ValueError("Qwen4 evaluation answer is incomplete: " +
                             str(result.incomplete_reason))
        return ModelReply(result.action_text, {
            **self.checkpoint, "host": self.host, "prompt_tokens": len(ids),
            "generated_tokens": len(result.generated_token_ids),
            "finish_reason": result.finish_reason})

    def _release(self) -> None:
        try:
            if self.backend is not None and self.model is not None:
                self.backend.close(self.model, self.tokenizer)
        finally:
            self.model = self.tokenizer = self.backend = None
            if self.lock_path is not None and self.lock_bytes is not None:
                if (self.lock_path.is_file() and not self.lock_path.is_symlink()
                        and self.lock_path.read_bytes() == self.lock_bytes):
                    self.lock_path.unlink()
                else:
                    raise RuntimeError("Qwen4 evaluation owner changed; lock retained")
            self.lock_path = None
            self.lock_bytes = None

    def __exit__(self, exc_type, exc, tb):
        self._release()
