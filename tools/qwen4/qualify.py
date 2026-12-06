"""Fail-closed local Qwen4/MLX LoRA qualification; never a study training run.

`metadata` reads local files only; `runtime` imports pinned MLX-LM without
loading model weights. `modules` and `one-step` require a fresh
Mac Mini lease receipt and a hash-pinned Unsloth MLX checkpoint/patch. The
one-step mode also requires one provenance-bound, already-tokenized R4 TRAIN
row; message-only preparation is deliberately rejected.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import struct
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / ".local"
STUDY_LOCAL = LOCAL / "qwen4-35b-a3b"
OUTPUT_ROOT = STUDY_LOCAL / "qualification"
TRAIN_YAML = ROOT / "scenarios/qwen4_continuity_v1/TRAIN.yaml"
PREP_MANIFEST = STUDY_LOCAL / "datasets/message-only-v1/manifest.json"
TRAIN_WITNESS = STUDY_LOCAL / "r4_witness/TRAIN_PREVIEW.jsonl"
MODEL_ID = "unsloth/Qwen4-35B-A3B-MLX-4bit"
ROW_SCHEMA = "research5.qwen4-supervised-row.v1"
IDENTITY_SCHEMA = "research5.qwen4-mlx-identity.v1"
LEASE_SCHEMA = "research5.qwen4-local-lease.v1"
FOREIGN_LOCKS = (
    Path("/Users/fdavaripour/repos/Research4/.local/validation/qwen38_shared_v1/inference.lock"),
    Path("/Users/fdavaripour/repos/sp_lense4/research4/.local/validation/qwen38_shared_v1/inference.lock"),
    Path("/Users/fdavaripour/repos/Research4/.local/monitor/local_game_service/service.lock"),
)
FOREIGN_PROCESS_MARKERS = (
    "mini_case_endpoint.py", "new_seed_case_endpoint.py",
    "game_training_launcher.py", "game_training_worker.py",
    "run_rank16_free_running.py", "serve_rank16_infrastructure.py",
    "serve_qwen_base_infrastructure.py", "mlx_lm.server",
    "/Research3/", "/SP_Lense_Research3/",
)
MAX_TOKENS = 640
RANKS = (4, 16)
PRESETS = ("expert_bank", "shared_block")
SCALE = 2.0
LR = 1e-5
PLE_PATCH_FILE = ROOT / "tools/qwen4/patches/ple_checkpoint_v1.py"
PLE_PATCH_SHA256 = "1bd64c5a0ee851e8b970deb96472aac792019c7c530642be1280727f063084c2"
PLE_PATCH_ID = "research5.qwen4-ple-checkpoint-v1"
MLX_LM_VERSION = "0.1.dev1+g3c5fda5c2"
MLX_TUNER_UTILS_SHA256 = "e1260940a0e974ed573ae59f348254b46628be8633347e10818f28b76d7809da"
MLX_TUNER_LORA_SHA256 = "b9bfcad99c2934cad484f73a21ec9b912756751531efd7aa4c0fa3fd4357f407"
MLX_MOE_SHA256 = "1084747fb08feb0a63fd5731cd96cbedc77d45cac70500cb92129a0bea8a4f0f"
MLX_QWEN4_MODEL_SHA256 = "00b0830da486a1be484a98f9706f3f567f6cde1fc95ee933183f6361429c5ddb"
MLX_QWEN4_LAYERS_SHA256 = "8c06ff2b5b25a113b53b63cf98065b4c0e4ee2aafb147a265d6cc1c02ab65f72"
MLX_TRAINER_SHA256 = "0b6027fdb11803e951ceee52c83a81f82daa922ea8c6b7ca6888953461064e8e"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")
LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
EXPERT_RAW_RE = re.compile(r"\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)\.")
EXPERT_SWITCH_RE = re.compile(r"\.mlp\.switch_mlp\.(?:gate_proj|up_proj|down_proj)\.")
ATTN_LINEAR = (
    "linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
    "linear_attn.in_proj_b", "linear_attn.in_proj_a", "linear_attn.out_proj",
)
ATTN_FULL = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
)
EXPERT_BANKS = ("mlp.switch_mlp.gate_proj", "mlp.switch_mlp.up_proj",
                "mlp.switch_mlp.down_proj")
SHARED_EXPERT = (
    "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
)


def targets_for_layer(layer_type: str, preset: str) -> tuple[str, ...]:
    if layer_type not in ("linear_attention", "full_attention") or preset not in PRESETS:
        raise GateError("Unknown Qwen4 layer type or target preset")
    attention = ATTN_FULL if layer_type == "full_attention" else ATTN_LINEAR
    return (*attention, *SHARED_EXPERT,
            *(EXPERT_BANKS if preset == "expert_bank" else ()))


class GateError(RuntimeError):
    """An identity, capacity, or scientific-protocol gate did not pass."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_file(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise GateError(f"Expected a JSON object: {path}")
    return value


def within_local(path: Path, *, must_exist: bool = True) -> Path:
    resolved = path.expanduser().resolve(strict=must_exist)
    if not resolved.is_relative_to(LOCAL.resolve()):
        raise GateError(f"Path must remain under Research5/.local: {path}")
    if "onedrive" in (part.lower() for part in resolved.parts):
        raise GateError("OneDrive is not a permitted model or output store")
    return resolved


def regular_file(path: Path) -> Path:
    if path.is_symlink() or not path.is_file():
        raise GateError(f"Expected a regular file: {path}")
    return path


def new_output(path: Path) -> Path:
    path = within_local(path, must_exist=False)
    if not path.is_relative_to(OUTPUT_ROOT.resolve()):
        raise GateError("Run directory must be a child of .local/qwen4-35b-a3b/qualification")
    if path == OUTPUT_ROOT.resolve():
        raise GateError("Use a fresh child run directory")
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_once(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def text_config(config: dict) -> dict:
    text = config.get("text_config", config)
    if not isinstance(text, dict):
        raise GateError("Qwen4 text_config is missing")
    if config.get("model_type") not in ("qwen4_moe", "qwen4_moe_text"):
        raise GateError("This is not the Qwen4 MoE architecture")
    required = {
        "num_hidden_layers": 40,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "hidden_size": 2048,
        "moe_intermediate_size": 512,
    }
    for name, expected in required.items():
        if text.get(name) != expected:
            raise GateError(f"Qwen4 {name} differs: {text.get(name)!r}")
    expected_layers = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention"
                       for i in range(40)]
    if text.get("layer_types") != expected_layers:
        raise GateError("Qwen4 30-linear/10-full layer order differs")
    return text


def quantization_bits(value) -> set[int]:
    found = set()
    if isinstance(value, dict):
        if type(value.get("bits")) is int:
            found.add(value["bits"])
        for item in value.values():
            found.update(quantization_bits(item))
    elif isinstance(value, list):
        for item in value:
            found.update(quantization_bits(item))
    return found


def inspect_shards(model_dir: Path) -> dict:
    index = json_file(regular_file(model_dir / "model.safetensors.index.json"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise GateError("Model index has no weight_map")
    shard_names = sorted(set(weight_map.values()))
    if any(not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors")
           for name in shard_names):
        raise GateError("Model index references an unsafe shard path")
    shards = {}
    for name in shard_names:
        path = regular_file(model_dir / name)
        with path.open("rb") as stream:
            size_bytes = stream.read(8)
            if len(size_bytes) != 8:
                raise GateError(f"Truncated safetensors header: {name}")
            header_size = struct.unpack("<Q", size_bytes)[0]
            if not 2 <= header_size <= 128 * 1024 * 1024:
                raise GateError(f"Unexpected safetensors header length: {name}")
            header = json.loads(stream.read(header_size))
        if not isinstance(header, dict):
            raise GateError(f"Invalid safetensors header: {name}")
        expected = {key for key, assigned in weight_map.items() if assigned == name}
        actual = set(header) - {"__metadata__"}
        if expected != actual:
            raise GateError(f"Index and safetensors header disagree: {name}")
        shards[name] = {"bytes": path.stat().st_size, "tensor_count": len(actual)}
    indices = sorted({int(match.group(1)) for key in weight_map
                      if (match := LAYER_RE.search(key))})
    if indices != list(range(40)):
        raise GateError(f"Shard index does not cover exactly 40 text blocks: {indices}")
    expert_raw = sum(bool(EXPERT_RAW_RE.search(key)) for key in weight_map)
    expert_switch = sum(bool(EXPERT_SWITCH_RE.search(key)) for key in weight_map)
    if expert_raw:
        raise GateError("Pinned Unsloth MLX artifact unexpectedly stores raw HF per-expert tensors")
    if expert_switch != 40 * 3 * 3:
        raise GateError(f"Expected 360 switch_mlp weight/scales/biases tensor keys, got {expert_switch}")
    return {
        "index_sha256": sha256(model_dir / "model.safetensors.index.json"),
        "weight_tensor_count": len(weight_map),
        "layers": indices,
        "expert_layout": "switch_mlp_three_projections",
        "raw_expert_tensor_count": expert_raw,
        "switch_mlp_tensor_count": expert_switch,
        "shards": shards,
        "total_shard_bytes": sum(item["bytes"] for item in shards.values()),
    }


def validate_identity(manifest_path: Path, model_dir: Path, patch_path: Path) -> dict:
    manifest_path = within_local(manifest_path)
    manifest = json_file(regular_file(manifest_path))
    if manifest.get("schema") != IDENTITY_SCHEMA or manifest.get("repo_id") != MODEL_ID:
        raise GateError("Identity manifest is not the Unsloth Qwen4 MLX checkpoint")
    revision = manifest.get("revision")
    if not isinstance(revision, str) or not HEX40.fullmatch(revision):
        raise GateError("Identity manifest needs a pinned 40-hex model revision")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise GateError("Identity manifest needs per-file SHA-256 hashes")
    required = {"config.json", "model.safetensors.index.json"}
    index = json_file(model_dir / "model.safetensors.index.json")
    required.update(index["weight_map"].values())
    if not required <= set(files):
        raise GateError(f"Identity hashes missing files: {sorted(required - set(files))}")
    for name, expected in files.items():
        if Path(name).name != name or not HEX64.fullmatch(str(expected)):
            raise GateError(f"Invalid identity entry: {name}")
        path = regular_file(model_dir / name)
        if sha256(path) != expected:
            raise GateError(f"Model file SHA-256 differs: {name}")
    patch_expected = manifest.get("patch_sha256")
    if not isinstance(patch_expected, str) or not HEX64.fullmatch(patch_expected):
        raise GateError("Identity manifest needs a pinned Unsloth patch SHA-256")
    if sha256(regular_file(patch_path)) != patch_expected:
        raise GateError("Unsloth Qwen4 patch SHA-256 differs")
    return {"revision": revision, "manifest_sha256": sha256(manifest_path),
            "files_verified": len(files), "patch_sha256": patch_expected}


def check_lease(path: Path, model_dir: Path,
                owner: str = "qwen4-qualification") -> dict:
    lease = json_file(regular_file(within_local(path)))
    if (lease.get("schema"), lease.get("owner")) != (LEASE_SCHEMA, owner):
        raise GateError(f"Missing Qwen4 {owner} model lease")
    if Path(str(lease.get("model_dir", ""))).expanduser().resolve() != model_dir:
        raise GateError("Model lease covers a different directory")
    expires = datetime.fromisoformat(str(lease.get("expires_utc", "")))
    if expires.tzinfo is None or expires <= datetime.now(timezone.utc):
        raise GateError("Model lease is expired")
    return {"owner": lease["owner"], "expires_utc": expires.isoformat(),
            "lease_sha256": sha256(path)}


def check_foreign_workloads() -> dict:
    """Read R4 locks and same-user processes; never acquire or remove them."""
    held = [str(path) for path in FOREIGN_LOCKS if path.exists()]
    result = subprocess.run(["ps", "-axo", "uid=,pid=,command="], text=True,
                            capture_output=True, timeout=10, check=True)
    matching = []
    for line in result.stdout.splitlines():
        fields = line.strip().split(None, 2)
        if len(fields) != 3:
            continue
        try:
            uid, pid = int(fields[0]), int(fields[1])
        except ValueError:
            continue
        if uid != os.getuid() or pid == os.getpid():
            continue
        command = fields[2]
        if any(marker.casefold() in command.casefold() for marker in FOREIGN_PROCESS_MARKERS):
            matching.append({"pid": pid, "command": command[:500]})
    if held or matching:
        raise GateError(f"Foreign Research4/Research3 workload active: locks={held}, processes={matching}")
    return {"foreign_locks_checked": [str(path) for path in FOREIGN_LOCKS],
            "same_user_process_markers_checked": list(FOREIGN_PROCESS_MARKERS),
            "active_foreign_workloads": 0}


def host_check() -> dict:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise GateError("Model loading is authorized only on Apple silicon")
    result = subprocess.run(["system_profiler", "SPHardwareDataType"],
                            text=True, capture_output=True, timeout=30, check=True)
    if not re.search(r"Model Name:\s*Mac mini\b", result.stdout, re.IGNORECASE):
        raise GateError("One-step Qwen4 qualification requires the Mac Mini")
    memory = int(subprocess.run(["sysctl", "-n", "hw.memsize"], text=True,
                                capture_output=True, timeout=5, check=True).stdout.strip())
    if memory < 60 * 1024**3:
        raise GateError("The Mac Mini has less than the planned 64 GiB memory class")
    return {"platform": platform.platform(), "machine": platform.machine(),
            "hostname": platform.node(), "physical_memory_bytes": memory,
            "model_name": "Mac mini"}


def read_row(path: Path, row_id: str | None, tokenizer_manifest: Path) -> tuple[dict, dict]:
    path = within_local(path)
    if path.name != "train.jsonl":
        raise GateError("One-step requires the sealed tokenized TRAIN JSONL file")
    sealed = json_file(regular_file(path.parent / "manifest.json"))
    if (sealed.get("schema"), sealed.get("training_ready"),
            sealed.get("tokenization_ready")) != (
                "research5.qwen4-tokenization-audit.v1", True, True):
        raise GateError("Tokenized dataset manifest is not training-ready")
    if sealed.get("outputs_sha256", {}).get("train.jsonl") != sha256(path):
        raise GateError("Tokenized TRAIN file differs from sealed dataset manifest")
    preparation = json_file(regular_file(PREP_MANIFEST))
    if preparation.get("schema") != "research5.qwen4-continuity-preparation.v1":
        raise GateError("R4 witness preparation manifest differs")
    if sha256(TRAIN_YAML) != preparation.get("train_yaml_sha256"):
        raise GateError("Copied TRAIN.yaml SHA-256 differs from frozen witness")
    if sha256(regular_file(TRAIN_WITNESS)) != preparation.get("train_preview_sha256"):
        raise GateError("Frozen R4 TRAIN_PREVIEW witness SHA-256 differs")
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    else:
        rows = [json_file(path)]
    matches = [row for row in rows if row_id is None or row.get("id") == row_id]
    if len(matches) != 1:
        raise GateError("Select exactly one tokenized TRAIN row with --row-id")
    row = matches[0]
    if row.get("schema") != ROW_SCHEMA or row.get("split") != "TRAIN" or row.get("training_ready") is not True:
        raise GateError("Message-only, DEV, or unqualified rows cannot train")
    for key in ("held_out_used", "exploitation_targets", "danger_in_model_input"):
        if row.get(key) is not False:
            raise GateError(f"Training boundary is not explicitly false: {key}")
    for key in ("train_yaml_sha256", "train_preview_sha256", "renderer_sha256"):
        if row.get(key) != preparation.get(key):
            raise GateError(f"Tokenized row provenance differs: {key}")
        if sealed.get(key) != preparation.get(key):
            raise GateError(f"Tokenized dataset provenance differs: {key}")
    tokenizer_manifest = regular_file(within_local(tokenizer_manifest))
    if row.get("tokenizer_manifest_sha256") != sha256(tokenizer_manifest) or \
            sealed.get("tokenizer_manifest_sha256") != sha256(tokenizer_manifest):
        raise GateError("Tokenized row tokenizer manifest SHA-256 differs")
    ids = row.get("input_ids")
    prefix = row.get("prompt_tokens")
    if (not isinstance(ids, list) or not 2 <= len(ids) <= MAX_TOKENS
            or any(type(token) is not int or not 0 <= token < 248320 for token in ids)
            or type(prefix) is not int or not 0 < prefix < len(ids)):
        raise GateError("Tokenized row IDs or supervised prefix boundary differ")
    if not isinstance(row.get("target_text"), str) or not row["target_text"]:
        raise GateError("Tokenized row has no exact target text")
    messages = row.get("messages")
    if (not isinstance(messages, list) or [item.get("role") for item in messages]
            != ["system", "user", "assistant"]):
        raise GateError("Expected R4 system/user/assistant supervised messages")
    return row, {"row_sha256": sha256(path), "row_id": row["id"],
                 "prompt_tokens": prefix, "target_tokens": len(ids) - prefix,
                 "tokenizer_manifest_sha256": sha256(tokenizer_manifest),
                 "preparation_manifest_sha256": sha256(PREP_MANIFEST)}


def validate_runtime_tokenizer(tokenizer, row: dict) -> None:
    options = row.get("render_options") or {
        "add_generation_prompt": True, "tokenize": True,
        "enable_thinking": True, "reasoning_effort": "low",
    }
    if not isinstance(options, dict) or options.get("tokenize") is not True:
        raise GateError("Tokenized row has invalid render options")
    prefix = tokenizer.apply_chat_template(row["messages"][:-1], **options)
    if not isinstance(prefix, list) or prefix != row["input_ids"][:row["prompt_tokens"]]:
        raise GateError("Loaded Unsloth tokenizer does not reproduce R4 visible prompt token IDs")
    full_options = dict(options, add_generation_prompt=False)
    full_ids = tokenizer.apply_chat_template(row["messages"], **full_options)
    if not isinstance(full_ids, list):
        raise GateError("Loaded Unsloth tokenizer returned a non-list full template")
    if row.get("template_newline_removed_after_eos") is True:
        if (len(full_ids) != len(row["input_ids"]) + 1 or
                full_ids[:-1] != row["input_ids"] or
                tokenizer.decode(full_ids[-1:], skip_special_tokens=False) != "\n"):
            raise GateError("Full Qwen4 template IDs differ after the single post-EOS newline")
    elif full_ids != row["input_ids"]:
        raise GateError("Full Qwen4 template IDs differ from tokenized row")
    suffix = tokenizer.decode(row["input_ids"][row["prompt_tokens"]:],
                              skip_special_tokens=False)
    if suffix != row["target_text"]:
        raise GateError("Loaded Unsloth tokenizer does not reproduce target suffix text")


def install_patch(path: Path) -> None:
    spec = importlib.util.spec_from_file_location("r5_pinned_unsloth_qwen4_patch", path)
    if spec is None or spec.loader is None:
        raise GateError("Cannot load pinned Unsloth Qwen4 patch")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    result = module.patch_qwen4_moe()
    if not isinstance(result, dict) or not result.get("mlx_lm"):
        raise GateError("Unsloth Qwen4 patch did not activate mlx-lm")


def inspect_lora_runtime() -> dict:
    """Pin the installed official MLX-LM converter without importing Zoo."""
    import mlx_lm.tuner.utils as tuner_utils
    import mlx_lm.tuner.lora as tuner_lora
    import mlx_lm.layers.moe as moe
    import mlx_lm.models.qwen4_exp.model as qwen4_model
    import mlx_lm.models.qwen4_exp.layers as qwen4_layers
    import mlx_lm.tuner.trainer as trainer

    version = importlib.metadata.version("mlx-lm")
    files = {"utils.py": tuner_utils.__file__, "lora.py": tuner_lora.__file__,
             "moe.py": moe.__file__, "qwen4_exp/model.py": qwen4_model.__file__,
             "qwen4_exp/layers.py": qwen4_layers.__file__,
             "trainer.py": trainer.__file__}
    expected = {"utils.py": MLX_TUNER_UTILS_SHA256,
                "lora.py": MLX_TUNER_LORA_SHA256, "moe.py": MLX_MOE_SHA256,
                "qwen4_exp/model.py": MLX_QWEN4_MODEL_SHA256,
                "qwen4_exp/layers.py": MLX_QWEN4_LAYERS_SHA256,
                "trainer.py": MLX_TRAINER_SHA256}
    hashes = {}
    for name, filename in files.items():
        path = regular_file(within_local(Path(filename)))
        hashes[name] = sha256(path)
    if version != MLX_LM_VERSION or hashes != expected:
        raise GateError("Installed MLX-LM LoRA converter differs from pinned Qwen4 runtime")
    if (tuner_utils.linear_to_lora_layers.__module__ != "mlx_lm.tuner.utils" or
            tuner_lora.LoRASwitchLinear.__module__ != "mlx_lm.tuner.lora"):
        raise GateError("MLX-LM LoRA converter module identities differ")
    return {"source": "ml-explore/mlx-lm", "commit":
            "3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca",
            "version": version, "source_sha256": hashes,
            "conversion": "mlx_lm.tuner.utils.linear_to_lora_layers"}


def checked_ple_checkpoint_patch() -> tuple[object, dict]:
    """Load a hash-pinned R5 checkpoint wrapper without changing MLX-LM."""
    source = regular_file(PLE_PATCH_FILE)
    digest = sha256(source)
    if digest != PLE_PATCH_SHA256:
        raise GateError("Research5 PLE checkpoint patch SHA-256 differs")
    spec = importlib.util.spec_from_file_location("r5_qwen4_ple_checkpoint_v1", source)
    if spec is None or spec.loader is None:
        raise GateError("Cannot import the pinned Research5 PLE checkpoint patch")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.PATCH_ID != PLE_PATCH_ID or not callable(module.checkpoint_layers):
        raise GateError("Research5 PLE checkpoint patch contract differs")
    return module, {"sha256": digest, "patch_id": PLE_PATCH_ID}


def validate_ple_probe(path: Path) -> dict:
    """Require the exact PLE checkpoint wrapper's tiny forward/VJP proof."""
    path = regular_file(within_local(path))
    receipt = json_file(path)
    if (receipt.get("schema"), receipt.get("status"), receipt.get("ple_patch_sha256"),
            receipt.get("forward_bit_identical"), receipt.get("baseline_gather_failure"),
            receipt.get("stopped_ids_vjp_passed"), receipt.get("loss_identical"),
            receipt.get("optimizer_updates"), receipt.get("model_weights_loaded")) != (
                "research5.qwen4-ple-checkpoint-probe.v1", "passed", PLE_PATCH_SHA256,
                True, True, True, True, 0, False):
        raise GateError("The pinned PLE checkpoint patch lacks a passing synthetic parity/VJP probe")
    if (receipt.get("no_checkpoint", {}).get("passed") is not True or
            receipt.get("stopped_ids_checkpoint", {}).get("nonzero_lora_b_gradients", 0) < 1 or
            receipt.get("lora_runtime", {}).get("source_sha256") != {
                "utils.py": MLX_TUNER_UTILS_SHA256,
                "lora.py": MLX_TUNER_LORA_SHA256,
                "moe.py": MLX_MOE_SHA256,
                "qwen4_exp/model.py": MLX_QWEN4_MODEL_SHA256,
                "qwen4_exp/layers.py": MLX_QWEN4_LAYERS_SHA256,
                "trainer.py": MLX_TRAINER_SHA256,
            }):
        raise GateError("PLE probe gradient or pinned runtime source differs")
    return {"path": str(path), "sha256": sha256(path),
            "patch_sha256": PLE_PATCH_SHA256}


def language_layers(model) -> list:
    """The pinned MLX-LM tuner consumes the model's text `layers` property."""
    layers = getattr(model, "layers", None)
    if not isinstance(layers, (list, tuple)) or len(layers) != 40:
        raise GateError("Loaded model does not expose exactly 40 decoder blocks via model.layers")
    return list(layers)


def audit_targets(model, text: dict, rank: int, preset: str) -> tuple[list, dict, dict]:
    import mlx.nn as nn
    from mlx_lm.layers.moe import QuantizedSwitchLinear

    layers = language_layers(model)
    inventories = []
    keys = set()
    def module_record(name, module):
        weight = getattr(module, "weight", None)
        shape = getattr(weight, "shape", None)
        bits = getattr(module, "bits", None)
        return {"name": name, "class": type(module).__name__,
                "weight_shape": [int(value) for value in shape] if shape is not None else None,
                "declared_bits": int(bits) if isinstance(bits, int) else None}
    for index, layer in enumerate(layers):
        modules = dict(layer.named_modules())
        expected = targets_for_layer(text["layer_types"][index], preset)
        missing = [name for name in expected if name not in modules]
        if missing:
            raise GateError(f"Layer {index} has missing Qwen4 targets: {missing}; available={list(modules)[:35]}")
        for name in expected:
            module = modules[name]
            if name in EXPERT_BANKS:
                if not isinstance(module, QuantizedSwitchLinear):
                    raise GateError(f"Layer {index} routed {name} is not pinned QuantizedSwitchLinear")
            elif not isinstance(module, (nn.Linear, nn.QuantizedLinear)) and not hasattr(module, "to_lora"):
                raise GateError(f"Layer {index} {name} cannot use pinned MLX-LM LoRA conversion")
            keys.add(name)
        routed = [module_record(name, modules[name])
                  for name in EXPERT_BANKS if name in modules]
        inventories.append({"layer": index, "attention": "full" if index % 4 == 3 else "linear",
                            "targets": [module_record(name, modules[name]) for name in expected],
                            "routed_expert_banks": routed})
    config = {"rank": rank, "scale": SCALE, "dropout": 0.0, "keys": sorted(keys)}
    expected_count = sum(len(row["targets"]) for row in inventories)
    if expected_count != (430 if preset == "expert_bank" else 310):
        raise GateError(f"Qwen4 target count differs: {expected_count}")
    return layers, {"rank": rank, "preset": preset,
                    "mapping_label": ("all40_attention_shared_and_routed_experts"
                                      if preset == "expert_bank" else
                                      "all40_attention_and_shared_expert_only"),
                    "expected_module_count": expected_count,
                    "layer_count": 40, "per_layer": inventories,
                    "relative_keys": sorted(keys),
                    "routed_experts_included": preset == "expert_bank",
                    "shared_expert_included": True}, config


def adapter_inventory(model, layers: list, selected: dict, config: dict) -> tuple[dict, list]:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from mlx_lm.tuner.lora import LoRALinear, LoRASwitchLinear

    model.freeze()
    linear_to_lora_layers(model, 40, config)
    attached = 0
    for row, layer in zip(selected["per_layer"], layers):
        modules = dict(layer.named_modules())
        for target in row["targets"]:
            module = modules.get(target["name"])
            expected_type = (LoRASwitchLinear if target["name"] in EXPERT_BANKS else LoRALinear)
            if not isinstance(module, expected_type) or not hasattr(module, "lora_a") or not hasattr(module, "lora_b"):
                raise GateError(f"Layer {row['layer']} target did not become LoRA: {target['name']}")
            attached += 1
    if attached != selected["expected_module_count"]:
        raise GateError(f"LoRA attached to {attached} targets, expected {selected['expected_module_count']}")
    params = list(tree_flatten(model.trainable_parameters()))
    if not params or any(not name.endswith((".lora_a", ".lora_b")) for name, _ in params):
        raise GateError("Trainable parameters include non-LoRA weights or are empty")
    mx.eval([value for _, value in params])
    tensor_count = len(params)
    if tensor_count != 2 * attached:
        raise GateError(f"Expected two trainable LoRA tensors per module, got {tensor_count}")
    elements = sum(int(value.size) for _, value in params)
    actual_weight_bytes = sum(int(getattr(value, "nbytes", int(value.size) * 4))
                              for _, value in params)
    # An explicit lower bound, not a prediction of MLX peak activation memory.
    return {"attached_modules": attached, "tensor_count": tensor_count,
            "trainable_elements": elements, "adapter_weight_bytes": actual_weight_bytes,
            "gradient_bytes_floor": elements * 4, "adam_state_bytes_floor": elements * 8,
            "optimizer":"Adam", "learning_rate": LR,
            "mlx_memory_after_attach": mlx_memory(mx)}, params


def enable_gradient_checkpointing(layers: list, *, ple_patch: bool = False):
    """Use official checkpointing, or the proven R5 PLE-ID wrapper."""
    if ple_patch:
        module, _ = checked_ple_checkpoint_patch()
        return module.checkpoint_layers(layers)
    from mlx_lm.tuner.trainer import grad_checkpoint

    originals = {}
    for layer in layers:
        cls = type(layer)
        if cls not in originals:
            originals[cls] = cls.__call__
            grad_checkpoint(layer)

    def restore():
        for cls, original in originals.items():
            cls.__call__ = original

    return restore


def mlx_memory(mx) -> dict:
    metal = getattr(mx, "metal", None)
    result = {}
    for label, method in (("active_bytes", "get_active_memory"),
                          ("cache_bytes", "get_cache_memory"),
                          ("peak_bytes", "get_peak_memory")):
        fn = getattr(metal, method, None)
        try:
            result[label] = int(fn()) if callable(fn) else None
        except Exception:
            result[label] = None
    return result


def routed_coverage(named_nonzero: list[tuple[str, bool]]) -> dict:
    """Report which of three switch_mlp routed expert B banks changed per block."""
    covered = [set() for _ in range(40)]
    for name, nonzero in named_nonzero:
        if not nonzero or not name.endswith(".lora_b") or ".mlp.switch_mlp." not in name:
            continue
        match = LAYER_RE.search(name)
        if match is None:
            continue
        layer = int(match.group(1))
        if not 0 <= layer < 40:
            continue
        projection = name.split(".mlp.switch_mlp.", 1)[1].removesuffix(".lora_b")
        if projection in ("gate_proj", "up_proj", "down_proj"):
            covered[layer].add(projection)
    return {"layers_with_all_three_banks": [i for i, banks in enumerate(covered)
                                      if banks == {"gate_proj", "up_proj", "down_proj"}],
            "per_layer_banks": {str(i): sorted(banks) for i, banks in enumerate(covered)}}


def model_logits(model, token_ids):
    output = model(token_ids)
    if isinstance(output, (tuple, list)):
        output = output[0]
    if hasattr(output, "logits"):
        output = output.logits
    return output


def estimate_memory(adapter: dict, physical_bytes: int, base_bytes: int) -> dict:
    lower_bound = (base_bytes + adapter["adapter_weight_bytes"]
                   + adapter["gradient_bytes_floor"] + adapter["adam_state_bytes_floor"])
    reserve = 12 * 1024**3
    return {"base_shard_bytes": base_bytes, "lower_bound_bytes": lower_bound,
            "physical_bytes": physical_bytes, "activation_and_os_reserve_bytes": reserve,
            "passes_conservative_floor": lower_bound + reserve < physical_bytes,
            "scope": "Lower bound only; MLX activations/cache and operating system can use more."}


def backward_without_checkpoint(model, tokenizer, row: dict, memory: dict,
                                lease_file: Path, model_dir: Path) -> dict:
    """One diagnostic VJP; never construct an optimizer or save an adapter."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    validate_runtime_tokenizer(tokenizer, row)
    if not memory["passes_conservative_floor"]:
        raise GateError("Adapter/gradient memory floor does not fit the Mini")
    ids = row["input_ids"]
    prefix = row["prompt_tokens"]
    tokens = mx.array(ids, dtype=mx.int32)
    labels = tokens[1:][None, :]
    mask = mx.array([1.0 if i + 1 >= prefix else 0.0
                     for i in range(len(ids) - 1)], dtype=mx.float32)[None, :]
    model.train()

    def loss_fn(active_model):
        logits = model_logits(active_model, tokens[:-1][None, :])
        per_token = nn.losses.cross_entropy(logits, labels, reduction="none")
        return mx.sum(per_token * mask) / (len(ids) - prefix)

    check_lease(lease_file, model_dir)
    check_foreign_workloads()
    started = time.perf_counter()
    loss, gradients = nn.value_and_grad(model, loss_fn)(model)
    mx.eval(loss, gradients)
    value = float(loss.item())
    nonzero_b = 0
    for name, gradient in tree_flatten(gradients):
        if not bool(mx.all(mx.isfinite(gradient)).item()):
            raise GateError(f"Nonfinite diagnostic gradient: {name}")
        if name.endswith(".lora_b") and bool(mx.any(gradient != 0).item()):
            nonzero_b += 1
    check_lease(lease_file, model_dir)
    check_foreign_workloads()
    if not math.isfinite(value) or nonzero_b == 0:
        raise GateError("No-checkpoint diagnostic loss/LoRA gradient is invalid")
    return {"status": "backward_without_checkpoint_passed",
            "gradient_checkpointing": False, "optimizer_updates": 0,
            "loss": value, "nonzero_lora_b_gradients": nonzero_b,
            "backward_wall_seconds": time.perf_counter() - started,
            "mlx_memory_after_backward": mlx_memory(mx),
            "scope": "Gradient-only compatibility probe; no optimizer, adapter or study result."}


def one_step(model, tokenizer, row: dict, output: Path, selected: dict,
             adapter: dict, config: dict, memory: dict,
             lease_file: Path, model_dir: Path) -> dict:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    started = time.perf_counter()
    validate_runtime_tokenizer(tokenizer, row)
    if not memory["passes_conservative_floor"]:
        raise GateError("Weights + LoRA/grad/Adam floor leave under 12 GiB for activation and OS")

    ids = row["input_ids"]
    prompt_tokens = row["prompt_tokens"]
    input_tokens = mx.array(ids[:-1], dtype=mx.int32)[None, :]
    labels = mx.array(ids[1:], dtype=mx.int32)[None, :]
    mask = mx.array([1.0 if index + 1 >= prompt_tokens else 0.0
                     for index in range(len(ids) - 1)], dtype=mx.float32)[None, :]
    target_count = len(ids) - prompt_tokens
    if int(mx.sum(mask).item()) != target_count:
        raise GateError("Causal supervised mask does not match target token count")
    model.train()

    def loss_fn(active_model):
        logits = model_logits(active_model, input_tokens)
        if tuple(logits.shape[:2]) != (1, len(ids) - 1):
            raise GateError("Qwen4 forward logits shape differs from supervised row")
        per_token = nn.losses.cross_entropy(logits, labels, reduction="none")
        return mx.sum(per_token * mask) / target_count

    initial = {}
    for name, value in tree_flatten(model.trainable_parameters()):
        if name.endswith(".lora_b"):
            initial[name] = bool(mx.any(value != 0).item())
    if any(initial.values()):
        raise GateError("Fresh LoRA-B tensors are not zero before the diagnostic update")
    optimizer = optim.Adam(learning_rate=LR)
    loss_grad = nn.value_and_grad(model, loss_fn)
    loss_before, gradients = loss_grad(model)
    mx.eval(loss_before, gradients)
    loss_value = float(loss_before.item())
    if not math.isfinite(loss_value):
        raise GateError("Initial supervised loss is nonfinite")
    expert_gradients = None
    if selected["preset"] == "expert_bank":
        gradient_nonzero = []
        for name, value in tree_flatten(gradients):
            if ".mlp.switch_mlp." in name and name.endswith(".lora_b"):
                if not bool(mx.all(mx.isfinite(value)).item()):
                    raise GateError("Routed expert LoRA-B gradient is nonfinite")
                gradient_nonzero.append((name, bool(mx.any(value != 0).item())))
        expert_gradients = routed_coverage(gradient_nonzero)
        if len(expert_gradients["layers_with_all_three_banks"]) != 40:
            raise GateError("Routed expert gate/up/down LoRA-B gradients do not cover all 40 blocks")
    check_lease(lease_file, model_dir)
    check_foreign_workloads()
    optimizer.update(model, gradients)
    mx.eval(model.parameters(), optimizer.state)
    after = list(tree_flatten(model.trainable_parameters()))
    nonzero_b_by_layer = [False] * 40
    routed_updates = []
    finite = True
    changed_b = 0
    for name, value in after:
        finite &= bool(mx.all(mx.isfinite(value)).item())
        if name.endswith(".lora_b") and bool(mx.any(value != 0).item()):
            changed_b += 1
            routed_updates.append((name, True))
            match = LAYER_RE.search(name)
            if match:
                nonzero_b_by_layer[int(match.group(1))] = True
    if not finite or not all(nonzero_b_by_layer):
        raise GateError("One-step adapter is nonfinite or at least one decoder block has no LoRA-B update")
    if changed_b == 0:
        raise GateError("Optimizer did not update any LoRA-B tensor")
    expert_updates = None
    if selected["preset"] == "expert_bank":
        expert_updates = routed_coverage(routed_updates)
        if len(expert_updates["layers_with_all_three_banks"]) != 40:
            raise GateError("Routed expert gate/up/down LoRA-B updates do not cover all 40 blocks")
    model.eval()
    loss_after = float(loss_fn(model).item())
    if not math.isfinite(loss_after):
        raise GateError("Post-update supervised loss is nonfinite")
    probe = mx.array(ids[: min(prompt_tokens, 32)], dtype=mx.int32)[None, :]
    reference_logits = model_logits(model, probe)[0, -1, :]
    reference_path = output / "reload_reference.safetensors"
    mx.save_safetensors(str(reference_path), {"final_logits": reference_logits})

    weights = {name: value for name, value in after}
    adapter_dir = output / "adapters"
    adapter_dir.mkdir()
    tensor_path = adapter_dir / "adapters.safetensors"
    mx.save_safetensors(str(tensor_path), weights)
    write_once(adapter_dir / "adapter_config.json", {
        "fine_tune_type": "lora", "num_layers": 40, "lora_parameters": config,
        "rank": config["rank"], "source": "R5 Qwen4 one-step setup diagnostic only",
    })
    result = {
        "status": "one_step_saved_pending_reload", "rank": config["rank"],
        "optimizer_updates": 1, "loss_before": loss_value, "loss_after": loss_after,
        "gradient_checkpointing": True,
        "changed_lora_b_tensors": changed_b, "all_40_layers_changed": True,
        "routed_expert_gradients": expert_gradients,
        "routed_expert_updates": expert_updates,
        "all_40_routed_expert_banks_changed": (
            selected["preset"] == "expert_bank" and
            len(expert_updates["layers_with_all_three_banks"]) == 40),
        "adapter_sha256": sha256(tensor_path),
        "adapter_config_sha256": sha256(adapter_dir / "adapter_config.json"),
        "reload_reference_sha256": sha256(reference_path),
        "one_step_wall_seconds": time.perf_counter() - started,
        "mlx_memory_after_step": mlx_memory(mx),
        "scope": "Synthetic one-step setup check; no R5 study result or behavioral claim.",
    }
    return result


def reload_check(model_dir: Path, patch_path: Path, adapter_dir: Path,
                 row: dict, lease_file: Path, reference_path: Path) -> dict:
    import mlx.core as mx
    import mlx_lm
    from mlx.utils import tree_flatten

    # Patch is idempotent by its own source contract; no second weight copy is
    # kept alive by the caller before entering this function.
    check_lease(lease_file, model_dir)
    check_foreign_workloads()
    install_patch(patch_path)
    model, tokenizer = mlx_lm.load(str(model_dir), adapter_path=str(adapter_dir), lazy=False)
    validate_runtime_tokenizer(tokenizer, row)
    saved = mx.load(str(adapter_dir / "adapters.safetensors"))
    reloaded = {name: value for name, value in tree_flatten(model.parameters())
                if name.endswith((".lora_a", ".lora_b"))}
    if set(saved) != set(reloaded) or any(saved[name].shape != value.shape
                                             for name, value in reloaded.items()):
        raise GateError("Reloaded LoRA tensor inventory differs from saved adapter")
    tensor_max_abs = 0.0
    for name, value in reloaded.items():
        difference = float(mx.max(mx.abs(value.astype(mx.float32) -
                                         saved[name].astype(mx.float32))).item())
        tensor_max_abs = max(tensor_max_abs, difference)
    if tensor_max_abs != 0:
        raise GateError(f"Reloaded LoRA tensor values differ (max abs {tensor_max_abs:g})")
    prefix = mx.array(row["input_ids"][: min(row["prompt_tokens"], 32)],
                      dtype=mx.int32)[None, :]
    logits = model_logits(model, prefix)
    mx.eval(logits[:, -1, :])
    if not bool(mx.all(mx.isfinite(logits[:, -1, :])).item()):
        raise GateError("Saved adapter reload produces nonfinite logits")
    reference = mx.load(str(reference_path))["final_logits"]
    compared = logits[0, -1, :]
    if reference.shape != compared.shape:
        raise GateError("Reloaded logits have a different vocabulary shape")
    logit_max_abs = float(mx.max(mx.abs(reference.astype(mx.float32) -
                                        compared.astype(mx.float32))).item())
    if not math.isfinite(logit_max_abs) or logit_max_abs > 1e-3:
        raise GateError(f"Reloaded logits differ from pre-save update ({logit_max_abs:g})")
    memory = mlx_memory(mx)
    del model, tokenizer, logits
    gc.collect()
    mx.clear_cache()
    return {"adapter_reload_verified": True, "finite_reload_logits": True,
            "reloaded_tensor_max_abs": tensor_max_abs,
            "reloaded_logit_max_abs": logit_max_abs,
            "mlx_memory_after_reload": memory}


def run(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    output = new_output(args.run_dir)
    result = {"schema": "research5.qwen4-lora-qualification.v1",
              "mode": args.mode, "rank": args.rank, "target_preset": args.preset,
              "started_utc": utc(),
              "status": "in_progress", "study_result": False}
    try:
        model_dir = within_local(args.model_dir)
        config_path = regular_file(model_dir / "config.json")
        model_config = json_file(config_path)
        text = text_config(model_config)
        bits = sorted(quantization_bits(model_config))
        if 4 not in bits:
            raise GateError("Local checkpoint lacks explicit 4-bit quantization metadata")
        shards = inspect_shards(model_dir)
        metadata = {"model_dir": str(model_dir), "config_sha256": sha256(config_path),
                    "model_type": model_config["model_type"], "text_layers": 40,
                    "num_experts": text["num_experts"], "experts_per_token": text["num_experts_per_tok"],
                    "declared_quant_bits": bits,
                    "quantization": model_config.get("quantization", model_config.get("quantization_config")),
                    **shards}
        write_once(output / "metadata.json", metadata)
        blockers = []
        if args.identity_manifest is None or args.patch_file is None:
            blockers.append("Pinned model identity manifest and Unsloth patch are required")
        if args.mode == "metadata":
            result.update(status="metadata_only", metadata=metadata,
                          blockers=blockers or ["Live MLX target and gradient audit not run"])
            write_once(output / "RESULT.json", {**result, "finished_utc": utc(),
                                                  "wall_seconds": time.perf_counter() - started})
            return 0
        if args.mode == "runtime":
            result.update(status="runtime_import_only", metadata=metadata,
                          host=host_check(), lora_runtime=inspect_lora_runtime(),
                          scope="Pinned official MLX-LM LoRA imports only; no model weights loaded")
            write_once(output / "RESULT.json", {**result, "finished_utc": utc(),
                                                  "wall_seconds": time.perf_counter() - started})
            return 0
        if blockers:
            raise GateError("; ".join(blockers))
        patch_path = regular_file(within_local(args.patch_file))
        identity = validate_identity(args.identity_manifest, model_dir, patch_path)
        result["identity"] = identity
        if args.lease_file is None:
            raise GateError("A fresh Mac model lease receipt is required")
        result["lease"] = check_lease(args.lease_file, model_dir)
        host = host_check()
        result["host"] = host
        result["foreign_guard"] = check_foreign_workloads()
        if args.rank == 16 and args.mode == "one-step":
            if args.rank4_result is None:
                raise GateError("Rank-16 qualification requires a passing rank-4 one-step receipt")
            prior = json_file(regular_file(within_local(args.rank4_result)))
            if (prior.get("status"), prior.get("rank"), prior.get("target_preset"),
                    prior.get("optimizer_updates"), prior.get("adapter_reload_verified")) != (
                        "passed", 4, args.preset, 1, True):
                raise GateError("Rank-4 one-step receipt is not a full pass")
            if prior.get("identity", {}).get("manifest_sha256") != identity["manifest_sha256"]:
                raise GateError("Rank-4 receipt used another model identity")
            if bool(prior.get("training_patch")) != args.ple_checkpoint_patch:
                raise GateError("Rank-4 receipt used another gradient patch mode")
        row = row_audit = None
        if args.mode in ("one-step", "backward-no-checkpoint"):
            if args.row is None or args.tokenizer_manifest is None:
                raise GateError("Backward diagnostics require a provenance-bound tokenized TRAIN row and tokenizer manifest")
            row, row_audit = read_row(args.row, args.row_id, args.tokenizer_manifest)
            result["row"] = row_audit
            if args.rank == 16 and prior.get("row") != row_audit:
                raise GateError("Rank-16 diagnostic row, tokenizer or preparation differs from rank-4")
        if args.ple_checkpoint_patch:
            if args.mode != "one-step" or args.ple_probe_result is None:
                raise GateError("PLE checkpoint patch needs a passing tiny PLE probe on one-step")
            result["ple_probe"] = validate_ple_probe(args.ple_probe_result)
            if args.rank == 16 and prior.get("ple_probe") != result["ple_probe"]:
                raise GateError("Rank-16 diagnostic uses another PLE checkpoint probe")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        install_patch(patch_path)
        import mlx.core as mx
        import mlx_lm

        result["runtime"] = {
            "mlx": importlib.metadata.version("mlx"),
            "lora": inspect_lora_runtime(),
        }
        if args.mode == "one-step" and args.ple_checkpoint_patch:
            _, result["training_patch"] = checked_ple_checkpoint_patch()
        model, tokenizer = mlx_lm.load(str(model_dir), lazy=False)
        check_lease(args.lease_file, model_dir)
        check_foreign_workloads()
        layers, selected, lora_config = audit_targets(model, text, args.rank, args.preset)
        selected["mapping_sha256"] = hashlib.sha256(json.dumps(selected["per_layer"],
            sort_keys=True).encode()).hexdigest()
        write_once(output / "targets.json", selected)
        adapter, _ = adapter_inventory(model, layers, selected, lora_config)
        write_once(output / "adapter_inventory.json", adapter)
        memory = estimate_memory(adapter, host["physical_memory_bytes"],
                                 shards["total_shard_bytes"])
        write_once(output / "memory_estimate.json", memory)
        if args.mode == "modules":
            result.update(status="module_audit_passed", targets=selected["mapping_sha256"],
                          adapter=adapter, memory=memory,
                          scope="Loaded/attached MLX LoRA, no optimizer or behavioral result")
            write_once(output / "RESULT.json", {**result, "finished_utc": utc(),
                                                  "wall_seconds": time.perf_counter() - started})
            return 0
        if args.rank == 16 and args.mode == "one-step" and prior.get("targets") != selected["mapping_sha256"]:
            raise GateError("Rank-16 target mapping differs from rank-4 qualification")
        result["targets"] = selected["mapping_sha256"]
        result["adapter"] = adapter
        result["memory"] = memory
        if args.mode == "backward-no-checkpoint":
            result.update(backward_without_checkpoint(model, tokenizer, row, memory,
                                                      args.lease_file, model_dir))
            write_once(output / "RESULT.json", {**result, "finished_utc": utc(),
                                                  "wall_seconds": time.perf_counter() - started})
            return 0
        restore_checkpointing = enable_gradient_checkpointing(
            layers, ple_patch=args.ple_checkpoint_patch)
        try:
            outcome = one_step(model, tokenizer, row, output, selected, adapter, lora_config,
                               memory, args.lease_file, model_dir)
        finally:
            restore_checkpointing()
        result.update(outcome)
        del model, tokenizer, layers, _
        gc.collect()
        mx.clear_cache()
        result.update(reload_check(model_dir, patch_path, output / "adapters", row,
                                   args.lease_file, output / "reload_reference.safetensors"))
        result["status"] = "passed"
        write_once(output / "RESULT.json", {**result, "finished_utc": utc(),
                                              "wall_seconds": time.perf_counter() - started})
        return 0
    except Exception as exc:
        result.update(status="failed", error_type=type(exc).__name__, error=str(exc),
                      traceback=traceback.format_exc(limit=6), finished_utc=utc(),
                      wall_seconds=time.perf_counter() - started)
        write_once(output / "RESULT.json", result)
        print(json.dumps({"status": "failed", "result": str(output / "RESULT.json"),
                          "error": str(exc)}), file=sys.stderr)
        return 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("metadata", "runtime", "modules",
                                         "backward-no-checkpoint", "one-step"))
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--rank", type=int, choices=RANKS, default=4)
    parser.add_argument("--preset", choices=PRESETS, default="expert_bank")
    parser.add_argument("--identity-manifest", type=Path)
    parser.add_argument("--patch-file", type=Path)
    parser.add_argument("--lease-file", type=Path)
    parser.add_argument("--row", type=Path)
    parser.add_argument("--row-id")
    parser.add_argument("--tokenizer-manifest", type=Path)
    parser.add_argument("--rank4-result", type=Path)
    parser.add_argument("--ple-checkpoint-patch", action="store_true",
                        help="Opt in to the R5 PLE IDs checkpoint wrapper after its tiny probe")
    parser.add_argument("--ple-probe-result", type=Path)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
