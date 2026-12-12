"""Assemble and validate the corrected Research5 curriculum without loading weights."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import game_ops_compact_v2_dataset as frozen
import game_ops_label_audit as labels
import game_ops_reliability_rows as supplement

game = frozen.original_game
DESTINATION = game.LOCAL / "datasets/game-reliability-v1"


def assemble():
    rows, corrections = labels.corrected_message_rows()
    additional, boundaries = supplement.training_rows()
    rows["train"].extend(additional)
    lineage = {
        "parent_manifest": boundaries["source_manifest_sha256"],
        "correction_overlay": corrections["overlay_sha256"],
        "supplement": boundaries["overlay_sha256"],
        "code": {Path(p).name: game.file_sha(Path(p)) for p in (
            __file__, labels.__file__, supplement.__file__, frozen.__file__)},
    }
    digest = game.sha(game.encoded(lineage))
    for split in rows.values():
        for row in split:
            game.require(row["source_manifest_sha256"] == lineage["parent_manifest"],
                         "Mixed parent manifests")
            row["parent_manifest_sha256"] = row["source_manifest_sha256"]
            row["source_manifest_sha256"] = digest
    return rows, lineage, corrections, boundaries


def build():
    rows, lineage, corrections, boundaries = assemble()
    reference, paired, pins = game.checked_tokenizers()
    source = game.sha(game.encoded(lineage))
    provenance = dict(pins, train_yaml_sha256=game.file_sha(frozen.SCENARIOS / "TRAIN.yaml"),
                      train_preview_sha256=game.sha(b"".join(game.encoded(r) for r in rows["train"])),
                      renderer_sha256=game.file_sha(Path(__file__)))
    files = {"source.json": game.encoded(lineage)}
    lengths, prompts = {}, set()
    for split, batch in rows.items():
        items = []
        convert = game.tokenize_control if split == "dev_controls" else game.tokenize_supervised
        for row in batch:
            item = convert(dict(row, schema=game.MESSAGE_SCHEMA), reference, paired, source, provenance)
            ids = item["input_ids"]
            key = tuple(ids[:item.get("prompt_tokens", len(ids))])
            game.require(key not in prompts, "Duplicate tokenized input " + row["id"])
            game.require(len(ids) <= frozen.MAX_FULL_TOKENS, "Row too long " + row["id"])
            prompts.add(key)
            item["schema"] = "research5.reliability." + split + ".v1"
            item["native_prompt_sha256"] = row["native_prompt_sha256"]
            items.append(item)
        files[split + ".jsonl"] = b"".join(game.encoded(item) for item in items)
        lengths[split] = max(len(item["input_ids"]) for item in items)
    result = dict(schema="research5.reliability.dataset.v1", checks=corrections,
        supplement=boundaries, counts={k: len(v) for k,v in rows.items()},
        max_full_tokens=lengths, duplicate_tokenized_prompts=0, tokenizer_parity=True,
        paired_revision=pins["paired_revision"], source_manifest_sha256=source,
        outputs_sha256={k:game.sha(v) for k,v in files.items()}, model_calls=0, weights_loaded=False)
    files["manifest.json"] = game.encoded(result)
    return files, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="Write once to ignored Research5 dataset storage")
    args = parser.parse_args()
    files, report = build()
    if args.save:
        game.write_once(DESTINATION, files)
    print(json.dumps(report, sort_keys=True))
