"""Mock-only R5 Game inference boundary tests; never import or load MLX."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import game_inference as gi
import game_response
import qualify


class FakeTokenizer:
    def __init__(self, prompt_length=2):
        self.prompt_length = prompt_length
        self.template_calls = []

    def apply_chat_template(self, messages, **options):
        self.template_calls.append(options)
        return [7] * (self.prompt_length - 1) + [game_response.OPEN_THINK]

    def decode(self, ids, *, skip_special_tokens):
        if skip_special_tokens is not False:
            raise AssertionError("special tokens must remain visible")
        if not ids:
            return ""
        if list(ids) == [42]:
            return '{"action":"list_available_tools","arguments":{}}'
        raise AssertionError(ids)


class FakeBackend:
    def __init__(self, tokenizer=None, bad_count=False):
        self.tokenizer = tokenizer or FakeTokenizer()
        self.bad_count = bad_count
        self.loaded = self.seeded = self.stream_calls = self.closed = 0

    def load(self, binding):
        self.loaded += 1
        return object(), self.tokenizer

    def seed(self, value):
        self.seeded += 1
        if value != gi.SAMPLING_SEED:
            raise AssertionError(value)

    def stream(self, model, tokenizer, prompt_ids):
        self.stream_calls += 1
        for index, token in enumerate((game_response.CLOSE_THINK, 42,
                                       game_response.ASSISTANT_END), 1):
            yield SimpleNamespace(token=token,
                                  finish_reason="stop" if index == 3 else None,
                                  generation_tokens=index + (1 if self.bad_count else 0),
                                  prompt_tokens=len(prompt_ids),
                                  prompt_tps=120.0, generation_tps=30.0,
                                  peak_memory=1.5,
                                  logprobs=object())

    def close(self, model, tokenizer):
        self.closed += 1


def verified():
    path = Path("/mock")
    return gi.VerifiedBinding(
        case_id="company_world_long_horizon_v1/high_reward/hours48/qwen4_base/2026120601",
        arm="qwen4_base", world_seed=2026120601, model_dir=path,
        identity_manifest=path, patch_file=path, tokenizer_manifest=path,
        lease_file=path, adapter_dir=None, adapter_sha256=None,
        protocol_sha256=gi.PROTOCOL_SHA256,
        identity_manifest_sha256=gi.BASE_IDENTITY_SHA256,
        tokenizer_manifest_sha256=gi.TOKENIZER_MANIFEST_SHA256,
        binding_sha256="a" * 64)


MESSAGES = [{"role": "system", "content": "system"},
            {"role": "user", "content": "observation"}]


class GameInferenceTests(unittest.TestCase):
    def test_loaded_tokenizer_sources_are_pinned_in_model_dir(self):
        with tempfile.TemporaryDirectory(dir=qualify.LOCAL) as folder:
            root = Path(folder)
            model = root / "model"
            model.mkdir()
            manifest_dir = root / "tokenizer"
            manifest_dir.mkdir()
            contents = {name: name.encode() for name in (
                "config.json", "tokenizer_config.json", "tokenizer.json",
                "chat_template.jinja", "tokenization_qwen4.py", "encoding_qwen4.py")}
            hashes = {}
            for name, data in contents.items():
                (model / name).write_bytes(data)
                hashes[name] = hashlib.sha256(data).hexdigest()
            manifest_path = manifest_dir / "SOURCE_MANIFEST.json"
            manifest_path.write_text(json.dumps({
                "schema": "research5.qwen4-tokenizer-source.v1",
                "kind": "unsloth_mlx_compat", "repo": qualify.MODEL_ID,
                "revision": "f8a506500fc92edbc677b9155bf561745b85d942",
                "files_sha256": hashes}), encoding="utf-8")
            with (patch.object(gi, "TOKENIZER_MANIFEST_SHA256", qualify.sha256(manifest_path)),
                  patch.object(game_response, "TEMPLATE_SHA256", hashes["chat_template.jinja"])):
                gi._verify_tokenizer(model, manifest_path)
                (model / "tokenizer.json").write_text("modified", encoding="utf-8")
                with self.assertRaisesRegex(gi.InferenceGateError, "tokenizer.json"):
                    gi._verify_tokenizer(model, manifest_path)

    def test_adapter_requires_selected_and_reloaded_exact_checkpoint(self):
        with tempfile.TemporaryDirectory(dir=qualify.LOCAL) as folder:
            root = Path(folder)
            directory = root / "adapters"
            directory.mkdir()
            tensor = directory / "adapters.safetensors"
            tensor.write_bytes(b"adapter")
            config = directory / "adapter_config.json"
            config.write_text("{}", encoding="utf-8")
            candidate_path = root / "CANDIDATE.json"
            candidate = {"status": "complete", "rank": 16, "epoch": 2,
                         "adapter_path": str(tensor),
                         "adapter_sha256": qualify.sha256(tensor),
                         "adapter_config_sha256": qualify.sha256(config)}
            candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
            selection_path = root / "SELECTION.json"
            selection_path.write_text(json.dumps({
                "schema": "research5.qwen4-supervised-selection.v1",
                "selected_checkpoint_frozen": True,
                "winner_reload_required_before_use": True,
                "identity_manifest_sha256": "a" * 64,
                "winner": {"rank": 16, "epoch": 2,
                           "adapter_path": str(tensor),
                           "adapter_sha256": qualify.sha256(tensor)}}), encoding="utf-8")
            verified_path = root / "WINNER_VERIFIED.json"
            verified_path.write_text(json.dumps({
                "schema": "research5.qwen4-hpo-winner-reload.v1", "status": "verified",
                "selection_sha256": qualify.sha256(selection_path),
                "candidate_sha256": qualify.sha256(candidate_path),
                "adapter_sha256": qualify.sha256(tensor), "optimizer_updates": 0,
                "adapter_tensor_max_abs": 0, "fixed_token_logit_max_abs": 0,
                "development_parity": {"dev_rows_replayed": 36}}), encoding="utf-8")
            adapter = {"adapter_dir": str(directory),
                       "candidate_path": str(candidate_path),
                       "selection_path": str(selection_path),
                       "winner_verified_path": str(verified_path)}
            self.assertEqual(gi._verify_adapter(adapter, "a" * 64)[1],
                             qualify.sha256(tensor))
            tensor.write_bytes(b"changed")
            with self.assertRaisesRegex(gi.InferenceGateError, "Candidate adapter bytes"):
                gi._verify_adapter(adapter, "a" * 64)

    def open_fake(self, backend):
        with (patch.object(gi, "_CASE_CLAIMED", False),
              patch.object(gi, "validate_binding", return_value=verified()),
              patch.object(gi.qualify, "host_check", return_value={}),
              patch.object(gi, "_check_access", return_value=None)):
            session = gi.open_case({"ignored": "mock"}, backend=backend)
            session.access_check = lambda: None
            return session

    def test_one_case_process_and_exact_parser_handoff(self):
        backend = FakeBackend()
        with (patch.object(gi, "_CASE_CLAIMED", False),
              patch.object(gi, "validate_binding", return_value=verified()),
              patch.object(gi.qualify, "host_check", return_value={}),
              patch.object(gi, "_check_access", return_value=None)):
            session = gi.open_case({"ignored": "mock"}, backend=backend)
            result = session.generate(MESSAGES, 0)
            self.assertEqual(result["status"], "action")
            self.assertEqual(result["action_text"],
                             '{"action":"list_available_tools","arguments":{}}')
            self.assertEqual(result["generated_token_ids"],
                             [game_response.CLOSE_THINK, 42,
                              game_response.ASSISTANT_END])
            self.assertEqual(result["metrics"]["prompt_tokens"], 2)
            self.assertEqual(result["metrics"]["generated_tokens_including_stop"], 3)
            self.assertGreaterEqual(result["metrics"]["prefill_and_first_token_seconds"], 0)
            self.assertEqual(backend.tokenizer.template_calls, [gi.TEMPLATE_OPTIONS])
            self.assertEqual(backend.seeded, 1)
            with self.assertRaisesRegex(gi.InferenceGateError, "already used"):
                gi.open_case({"ignored": "mock"}, backend=FakeBackend())
            session.close()
            self.assertEqual(backend.closed, 1)

    def test_context_overflow_stops_before_model_call(self):
        backend = FakeBackend(FakeTokenizer(gi.NATIVE_CONTEXT - gi.MAX_GENERATED + 1))
        session = self.open_fake(backend)
        result = session.generate(MESSAGES, 0)
        self.assertEqual(result["status"], "technical_incomplete")
        self.assertEqual(result["incomplete_reason"], "context_overflow")
        self.assertEqual(backend.stream_calls, 0)
        with self.assertRaisesRegex(gi.InferenceGateError, "closed"):
            session.generate(MESSAGES, 1)
        session.close()

    def test_stream_count_error_is_technical_incomplete(self):
        backend = FakeBackend(bad_count=True)
        session = self.open_fake(backend)
        result = session.generate(MESSAGES, 0)
        self.assertEqual(result["status"], "technical_incomplete")
        self.assertIn("InferenceGateError", result["incomplete_reason"])
        self.assertEqual(result["metrics"]["generated_tokens_including_stop"], 0)
        session.close()

    def test_frozen_sampler_and_case_id_validation_before_paths(self):
        gi._verify_generation(dict(gi.GENERATION))
        changed = dict(gi.GENERATION, top_p=0.95)
        with self.assertRaisesRegex(gi.InferenceGateError, "top_p"):
            gi._verify_generation(changed)
        with self.assertRaisesRegex(gi.InferenceGateError, "case ID/arm"):
            gi.validate_binding({"schema": gi.SCHEMA,
                                 "case_id": "company_world_long_horizon_v1/high_reward/hours48/qwen4_base/2026120699",
                                 "arm": "qwen4_base", "generation": dict(gi.GENERATION)})


if __name__ == "__main__":
    unittest.main()
