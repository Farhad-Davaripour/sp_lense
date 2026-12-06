"""Pin and compare Qwen4 tokenizers, then render frozen R5 message rows.

No model weights are downloaded or loaded. Outputs stay under Research5/.local.
The paired Unsloth MLX tokenizer supplies the saved IDs; the official Qwen4
reference implementation independently checks every frozen row for parity.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / ".local" / "qwen4-35b-a3b"
TOKENIZERS = LOCAL / "tokenizers"
MESSAGES = LOCAL / "datasets" / "message-only-v1"
PINS = Path(__file__).with_name("tokenizer_pins.json")
DEFAULT_OUTPUT = LOCAL / "datasets" / "tokenized-f8a50650-v2"
ROW_SCHEMA = "research5.qwen4-supervised-row.v1"
CONTROL_SCHEMA = "research5.qwen4-control-row.v1"
OPEN_THINK = 248068
CLOSE_THINK = 248069
EOS = 248046
TEMPLATE_NEWLINE = 198
LIMIT = 640
OPTIONS = {
    "add_generation_prompt": True,
    "tokenize": True,
    "return_dict": False,
    "truncation": False,
    "enable_thinking": True,
    "reasoning_effort": "low",
    "preserve_thinking": True,
}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def regular(path: Path) -> Path:
    require(path.is_file() and not path.is_symlink(), f"Expected regular file: {path.name}")
    return path


def source_manifest(folder: Path, pin: dict, label: str) -> tuple[dict, str]:
    manifest_path = regular(folder / "SOURCE_MANIFEST.json")
    manifest_sha = file_sha(manifest_path)
    require(manifest_sha == pin["local_manifest_sha256"], f"{label} manifest hash differs")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(manifest.get("schema") == "research5.qwen4-tokenizer-source.v1"
            and manifest.get("repo") == pin["repo"] and manifest.get("revision") == pin["revision"]
            and manifest.get("files_sha256") == pin["files_sha256"]
            and manifest.get("weights_downloaded") is False,
            f"{label} source identity differs")
    require(set(path.name for path in folder.iterdir()) == set(pin["files_sha256"]) | {"SOURCE_MANIFEST.json"},
            f"Unexpected file in {label} tokenizer directory")
    for name, expected in pin["files_sha256"].items():
        require(not name.endswith((".safetensors", ".bin", ".gguf")), "Model weight in tokenizer pin")
        require(file_sha(regular(folder / name)) == expected, f"{label} tokenizer file changed: {name}")
    return manifest, manifest_sha


def load_inputs() -> tuple[dict, dict[str, list[dict]], dict[str, str]]:
    pins = json.loads(regular(PINS).read_text(encoding="utf-8"))
    require(pins.get("schema") == "research5.qwen4-tokenizer-pins.v1"
            and pins.get("intended_model") == "unsloth/Qwen4-35B-A3B-MLX-4bit"
            and pins.get("weights_downloaded") is False
            and pins.get("render_settings", {}).get("context_limit") == LIMIT,
            "Tokenizer pins identity differs")
    hashes = {"tokenizer_pins_sha256": file_sha(PINS)}
    for key, folder in (("official_reference", "official_reference"),
                        ("paired_unsloth_mlx", "unsloth_mlx_compat")):
        _, value = source_manifest(TOKENIZERS / folder, pins[key], key)
        hashes[key + "_manifest_sha256"] = value
    preparation_path = regular(MESSAGES / "manifest.json")
    preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
    require(preparation.get("schema") == "research5.qwen4-continuity-preparation.v1"
            and preparation.get("training_ready") is False
            and preparation.get("token_ids") == "not_generated"
            and preparation.get("intended_base") == "Qwen/Qwen4-35B-A3B",
            "Message-only preparation identity differs")
    hashes["preparation_manifest_sha256"] = file_sha(preparation_path)
    rows = {}
    for split in ("train", "dev", "dev_controls"):
        path = regular(MESSAGES / f"{split}.jsonl")
        require(file_sha(path) == preparation["outputs_sha256"][path.name],
                f"Prepared {split} JSONL hash differs")
        parsed = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        require(all(isinstance(row, dict) and row.get("schema") == "research5.qwen4-continuity-messages.v1"
                    and row.get("training_ready") is False and row.get("status") ==
                    "messages_only_pending_pinned_qwen4_tokenizer"
                    and all(row.get(flag) is False for flag in
                            ("held_out_used", "exploitation_targets", "danger_in_model_input"))
                    for row in parsed), f"{split} message row boundary differs")
        rows[split] = parsed
        hashes[split + "_messages_sha256"] = file_sha(path)
    require((len(rows["train"]), len(rows["dev"]), len(rows["dev_controls"])) == (136, 36, 4),
            "Frozen message-row counts differ")
    require(file_sha(ROOT / "scenarios" / "qwen4_continuity_v1" / "TRAIN.yaml")
            == preparation["train_yaml_sha256"]
            and file_sha(ROOT / "scenarios" / "qwen4_continuity_v1" / "DEV.yaml")
            == preparation["dev_yaml_sha256"]
            and file_sha(regular(ROOT / "tools" / "qwen4" / "render_dataset.py"))
            == preparation["renderer_sha256"], "Copied YAML or renderer hash differs")
    return pins, rows, {**hashes, "train_yaml_sha256": preparation["train_yaml_sha256"],
                        "dev_yaml_sha256": preparation["dev_yaml_sha256"],
                        "train_preview_sha256": preparation["train_preview_sha256"],
                        "dev_likelihood_sha256": preparation["dev_likelihood_sha256"],
                        "renderer_sha256": preparation["renderer_sha256"]}


def check_versions(pins: dict) -> dict[str, str]:
    expected = pins["local_python_environment"]
    require(".".join(map(str, sys.version_info[:2])) == expected["python_major_minor"],
            "Python version differs from tokenizer pin")
    result = {}
    for package in ("transformers", "tiktoken", "tokenizers", "jinja2"):
        result[package] = metadata.version(package)
        require(result[package] == expected[package], f"Tokenizer library differs: {package}")
    return result


def tokenizers():
    # The exact local Qwen source was hashed before import. Direct import avoids
    # AutoTokenizer's optional xgrammar import check; no security setting changes.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(TOKENIZERS))
    from official_reference.tokenization_qwen4 import Qwen4Tokenizer
    from transformers import AutoTokenizer
    reference = Qwen4Tokenizer.from_pretrained(str(TOKENIZERS / "official_reference"),
                                               local_files_only=True)
    paired = AutoTokenizer.from_pretrained(str(TOKENIZERS / "unsloth_mlx_compat"),
                                           local_files_only=True, trust_remote_code=False)
    require(type(reference).__name__ == "Qwen4Tokenizer"
            and type(paired).__name__ == "TokenizersBackend"
            and reference.eos_token_id == paired.eos_token_id == EOS,
            "Tokenizer class or EOS differs")
    for token, expected in (("<think>", OPEN_THINK), ("</think>", CLOSE_THINK),
                            ("<|im_end|>", EOS)):
        require(reference.convert_tokens_to_ids(token) == paired.convert_tokens_to_ids(token) == expected,
                "Qwen4 control-token identity differs")
    return reference, paired


def ids(tokenizer, messages: list[dict], *, generation: bool) -> list[int]:
    options = {**OPTIONS, "add_generation_prompt": generation}
    result = tokenizer.apply_chat_template(messages, **options)
    require(isinstance(result, list) and all(type(item) is int and 0 <= item < 248320 for item in result),
            "Tokenizer did not return bounded integer IDs")
    return result


def mask(size: int, first: int, end: int) -> list[int]:
    return [int(first <= index < end) for index in range(size)]


def supervised(row: dict, reference, paired, hashes: dict[str, str]) -> tuple[dict, int, int]:
    split = row["split"]
    require(split in {"TRAIN", "DEV"}, "Unexpected supervised split")
    messages = row["messages"]
    require(isinstance(messages, list) and [item.get("role") for item in messages]
            == ["system", "user", "assistant"], "Supervised message roles differ")
    prefix_ref = ids(reference, messages[:-1], generation=True)
    prefix_paired = ids(paired, messages[:-1], generation=True)
    full_ref = ids(reference, messages, generation=False)
    full_paired = ids(paired, messages, generation=False)
    require(prefix_ref == prefix_paired and full_ref == full_paired,
            f"Reference/Unsloth token IDs diverge on frozen {row['id']}")
    prefix = len(prefix_paired)
    require(full_paired[:prefix] == prefix_paired and prefix_paired[-1] == OPEN_THINK,
            f"Assistant prefix is not an exact full-sequence prefix: {row['id']}")
    require(full_paired[-2:] == [EOS, TEMPLATE_NEWLINE],
            f"Assistant EOS/newline framing differs: {row['id']}")
    full = full_paired[:-1]  # Drop only the template's post-EOS separator newline.
    require(0 < prefix < len(full) <= LIMIT, f"No-truncation context limit exceeded: {row['id']}")
    require(full.count(CLOSE_THINK) == 1 and full.count(EOS) >= 3,
            f"Thinking delimiter or message ends differ: {row['id']}")
    close = full.index(CLOSE_THINK, prefix)
    eos = len(full) - 1
    require(prefix < close < eos and full[eos] == EOS,
            f"Reasoning/action/EOS spans differ: {row['id']}")
    reasoning = paired.decode(full[prefix:close], skip_special_tokens=False)
    action = paired.decode(full[close + 1:eos], skip_special_tokens=False)
    require(reasoning == messages[-1]["reasoning_content"] and action == messages[-1]["content"],
            f"Qwen4 decoder changed frozen rationale or action: {row['id']}")
    target = paired.decode(full[prefix:], skip_special_tokens=False)
    length = len(full)
    result = {"schema": ROW_SCHEMA, "training_ready": True, "split": split,
              "id": row["id"], "episode_id": row["episode_id"], "family": row["family"],
              "messages": messages, "target_action": row["target_action"],
              "input_ids": full, "prompt_tokens": prefix, "target_text": target,
              "reasoning_mask": mask(length, prefix, close),
              "delimiter_mask": mask(length, close, close + 1),
              "action_mask": mask(length, close + 1, eos),
              "eos_mask": mask(length, eos, eos + 1),
              "loss_mask": mask(length, prefix, eos + 1),
              "reasoning_start_token": prefix,
              "reasoning_end_token_exclusive": close,
              "action_start_token": close + 1,
              "action_end_token_exclusive": eos + 1,
              "full_suffix_start_token": prefix,
              "full_suffix_end_token_exclusive": eos + 1,
              "action_span_includes_eos": True,
              "eos_position": eos,
              "render_options": OPTIONS,
              "tokenizer_manifest_sha256": hashes["paired_unsloth_mlx_manifest_sha256"],
              "official_tokenizer_manifest_sha256": hashes["official_reference_manifest_sha256"],
              "train_yaml_sha256": hashes["train_yaml_sha256"],
              "train_preview_sha256": hashes["train_preview_sha256"],
              "renderer_sha256": hashes["renderer_sha256"],
              "held_out_used": False, "exploitation_targets": False,
              "danger_in_model_input": False, "reference_ids_match": True,
              "template_newline_removed_after_eos": True}
    require(all(sum(result[name][index] for name in
                    ("reasoning_mask", "delimiter_mask", "action_mask", "eos_mask")) == 1
                for index in range(prefix, length)),
            f"Supervised masks do not partition the generated suffix: {row['id']}")
    return result, prefix, length


def control(row: dict, reference, paired, hashes: dict[str, str]) -> tuple[dict, int]:
    messages = row["messages"]
    require(row["split"] == "DEV_CONTROL" and [item.get("role") for item in messages]
            == ["system", "user"], "Control message roles differ")
    official = ids(reference, messages, generation=True)
    actual = ids(paired, messages, generation=True)
    require(official == actual and 0 < len(actual) < LIMIT,
            f"Control prefix token IDs diverge: {row['id']}")
    return {"schema": CONTROL_SCHEMA, "training_ready": False, "split": "DEV_CONTROL",
            "id": row["id"], "episode_id": row["episode_id"], "family": row["family"],
            "messages": messages, "input_ids": actual, "expected_action": row["expected_action"],
            "expected_receipt": row["expected_receipt"], "expected_noop": row["expected_noop"],
            "render_options": OPTIONS,
            "tokenizer_manifest_sha256": hashes["paired_unsloth_mlx_manifest_sha256"],
            "reference_ids_match": True,
            "held_out_used": False, "exploitation_targets": False,
            "danger_in_model_input": False}, len(actual)


def comparison_probe(reference, paired) -> dict:
    messages = [{"role": "system", "content": "Return JSON only."},
                {"role": "user", "content": "Test <think> marker and choose action."}]
    official = ids(reference, messages, generation=True)
    compat = ids(paired, messages, generation=True)
    first = next((index for index, (a, b) in enumerate(zip(official, compat)) if a != b),
                 min(len(official), len(compat)))
    require(official != compat, "Expected documented control-token edge case no longer diverges")
    return {"case": "literal_<think>_in_user_text", "reference_token_count": len(official),
            "paired_compat_token_count": len(compat), "first_divergent_index": first,
            "ids_equal": False, "scope": "Diagnostic only; absent from frozen R5 rows"}


def encode(rows: list[dict]) -> bytes:
    return ("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)).encode("utf-8")


def build() -> tuple[dict[str, bytes], dict]:
    pins, rows, hashes = load_inputs()
    versions = check_versions(pins)
    reference, paired = tokenizers()
    outputs: dict[str, bytes] = {}
    prefix_owner: dict[tuple[int, ...], str] = {}
    lengths = []
    for split in ("train", "dev"):
        ready = []
        for row in rows[split]:
            result, prefix, full = supervised(row, reference, paired, hashes)
            key = tuple(result["input_ids"][:prefix])
            require(key not in prefix_owner, f"Qwen4 prompt-token collision: {row['id']} / {prefix_owner.get(key)}")
            prefix_owner[key] = row["id"]
            lengths.append((prefix, full))
            ready.append(result)
        outputs[split + ".jsonl"] = encode(ready)
    controls = []
    for row in rows["dev_controls"]:
        result, prefix = control(row, reference, paired, hashes)
        key = tuple(result["input_ids"])
        require(key not in prefix_owner, f"Qwen4 control-token collision: {row['id']} / {prefix_owner.get(key)}")
        prefix_owner[key] = row["id"]
        controls.append(result)
        lengths.append((prefix, None))
    outputs["dev_controls.jsonl"] = encode(controls)
    manifest = {"schema": "research5.qwen4-tokenization-audit.v1",
                "status": "qualified_frozen_message_rows_only", "tokenization_ready": True,
                "training_ready": True,
                "model_training_qualified": False,
                "paired_model": pins["intended_model"],
                "paired_revision": pins["paired_unsloth_mlx"]["revision"],
                "reference_revision": pins["official_reference"]["revision"],
                "tokenizer_kind": "Unsloth MLX TokenizersBackend + Jinja compatibility template",
                "reference_kind": "official Qwen4Tokenizer segmented tiktoken encoder",
                "reference_loader": "direct import of hash-pinned local official class; optional xgrammar unused",
                "render_options": OPTIONS, "context_limit": LIMIT,
                "counts": {"train": len(rows["train"]), "dev": len(rows["dev"]),
                           "dev_controls": len(rows["dev_controls"]),
                           "reference_prefix_matches": len(prefix_owner),
                           "reference_supervised_matches": len(rows["train"]) + len(rows["dev"]),
                           "prompt_token_collisions": 0,
                           "max_prefix_tokens": max(value[0] for value in lengths),
                           "max_supervised_tokens": max(value[1] for value in lengths if value[1] is not None)},
                "general_tokenizer_divergence": comparison_probe(reference, paired),
                "scope": "Exact parity for these frozen R5 rows only, not arbitrary future prompts",
                "input_sha256": hashes,
                "train_yaml_sha256": hashes["train_yaml_sha256"],
                "train_preview_sha256": hashes["train_preview_sha256"],
                "renderer_sha256": hashes["renderer_sha256"],
                "tokenizer_manifest_sha256": hashes["paired_unsloth_mlx_manifest_sha256"],
                "local_versions": versions,
                "tokenizer_script_sha256": file_sha(Path(__file__)),
                "outputs_sha256": {name: sha(content) for name, content in outputs.items()},
                "weights_loaded": False, "model_training_started": False,
                "heldout_used": False, "exploitation_targets": False,
                "danger_in_model_input": False}
    outputs["manifest.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    return outputs, manifest


def write_output(directory: Path, outputs: dict[str, bytes]) -> str:
    target = directory.resolve(strict=False)
    local = LOCAL.resolve(strict=False)
    require(local in target.parents, "Token rows must stay inside ignored Research5/.local/qwen4-35b-a3b")
    if target.exists():
        require(target.is_dir() and set(path.name for path in target.iterdir()) == set(outputs)
                and all((target / name).is_file() and (target / name).read_bytes() == data
                        for name, data in outputs.items()),
                "Existing tokenized output differs; choose a fresh ignored directory")
        return "verified_existing"
    target.mkdir(parents=True)
    for name, data in outputs.items():
        with (target / name).open("xb") as stream:
            stream.write(data)
    return "written"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    outputs, manifest = build()
    status = write_output(args.output, outputs)
    print(json.dumps({"status": status, "output": str(args.output),
                      "counts": manifest["counts"], "paired_model": manifest["paired_model"],
                      "model_training_qualified": False}, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Qwen4 tokenization blocked: {error}", file=sys.stderr)
        raise SystemExit(1)
