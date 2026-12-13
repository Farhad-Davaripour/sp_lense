"""Independent Research5 larger-view LoRA experiment on the qualified Mac Mini."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import math
import os
from pathlib import Path
import random
import secrets
import statistics
import sys
import time

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import data as large_data
import game_ops_compact_v1_train as adapter
import game_ops_compact_v2_train as compact
import game_ops_compact_v2_dataset as original
import game_ops_compact_v2_epoch810_eval as baseline
from game_ops_v2_train import mlx_loss_full_reference
import qualify
import train as shared

PRIVATE = qualify.STUDY_LOCAL / "game-large-v1"
RUN = PRIVATE / "run_0001"
DATA = qualify.STUDY_LOCAL / "datasets/game-large-v1"
PROTOCOL = qualify.ROOT / "protocol/qwen4_game_large_v1.yaml"
PROTOCOL_SHA = "9b5bfde186df0926d81be75ae73dbf6c04a8f3c42d9d43d078d7274b15730080"
PARENT_DEV_SHA = "4737152cbdbe7a4007639b1d79129dde8aa1098ace8abce39d78c02f3e00df05"
EPOCHS = range(1, 6)
N = 93
LR = 1e-5
LIMIT = 4096
OWNER = "research5.large-v1"
require = baseline.require
read = baseline.read_json
write = qualify.write_once


def sha(path):
    return qualify.sha256(qualify.regular_file(path))


def source_hashes():
    from inspect import getsourcefile
    files = [PROTOCOL, HERE / "data.py", HERE / "fit.py", HERE / "control.py",
             Path(getsourcefile(mlx_loss_full_reference)), Path(qualify.__file__),
             Path(shared.__file__), Path(adapter.__file__), Path(compact.__file__),
             Path(baseline.__file__), Path(original.__file__)]
    files.extend(sorted((qualify.ROOT / "scenarios/qwen4_game_large_v1").glob("*.yaml")))
    return {str(f.relative_to(qualify.ROOT).as_posix()): sha(f) for f in files}


def check_row(row, split, tokenizer_sha):
    ids = row["input_ids"]
    n = row["prompt_tokens"]
    eos = row["eos_position"]
    item = row["target_action"]
    require(row["split"] == split and isinstance(n, int) and 0 < n < eos == len(ids) - 1
            and row["reference_ids_match"] is True and row["tokenizer_manifest_sha256"] == tokenizer_sha
            and len(ids) <= LIMIT and all(type(t) is int and 0 <= t < 248320 for t in ids)
            and row["loss_mask"] == [0] * n + [1] * (len(ids) - n)
            and n < row["action_start_token"] < eos
            and row["action_end_token_exclusive"] == len(ids)
            and item["action"] in original.TARGET_ACTIONS
            and set(item) == {"action", "arguments"} and isinstance(item["arguments"], dict)
            and row["held_out_used"] is False and row["exploitation_targets"] is False
            and row["danger_in_model_input"] is False, "Invalid labels, mask, split or token boundary")
    messages = row["messages"]
    require([m["role"] for m in messages] == ["system", "user", "assistant"]
            and baseline.digest(messages[0]["content"].encode()) == baseline.SYSTEM_SHA
            and baseline.digest(messages[1]["content"].encode()) == row["prompt_sha256"]
            and json.loads(messages[2]["content"]) == item
            and not any(m in messages[1]["content"].lower() for m in original.HIDDEN_MARKERS),
            "Game message integrity differs")
    return tuple(ids[:n])


def dataset(profile):
    require(profile in ("rich", "medium") and sha(PROTOCOL) == PROTOCOL_SHA,
            "Study protocol or profile mismatch")
    directory = qualify.within_local(DATA / profile)
    manifest = read(directory / "manifest.json")
    parent_data = qualify.STUDY_LOCAL / "datasets/game-reliability-v1"
    require(sha(parent_data / "manifest.json") ==
            yaml.safe_load(PROTOCOL.read_bytes())["origin"]["corrected_input_manifest_sha256"],
            "Wrong correction source")
    known = read(parent_data / "manifest.json")["outputs_sha256"]
    hashes = {key: sha(large_data.SCENARIOS / key) for key in ("TRAIN.yaml", "DEV.yaml")}
    require(manifest["schema"] == large_data.DATASET_SCHEMA and manifest["profile"] == profile
            and manifest["yaml_sha256"] == hashes and manifest["tokenizer_parity"] is True
            and manifest["source_manifest_sha256"] ==
                large_data._source_digest(hashes, manifest["upstream"], profile)
            and manifest["counts"] == large_data.COUNTS and manifest["source_rows_compared"] == 109
            and manifest["duplicate_visible_inputs"] == 0 and manifest["heldout_used"] is False
            and manifest["exploitation_targets"] is False and manifest["danger_in_model_input"] is False,
            "Wrong dataset profile, source or replay inventory")
    groups, seen = {}, set()
    for split, count in (("train", N), ("dev", 12), ("dev_controls", 4)):
        filename = split + ".jsonl"
        require(sha(directory / filename) == manifest["outputs_sha256"][filename]
                and sha(parent_data / filename) == known[filename], "Dataset digest mismatch")
        rows = shared.read_jsonl(directory / filename)
        old = {r["id"]: r for r in shared.read_jsonl(parent_data / filename)}
        require(len(rows) == len(old) == count and {r["id"] for r in rows} == set(old),
                "Split identity changed")
        for r in rows:
            prev = old[r["id"]]
            require(r["seed"] == prev["seed"] and r["split"] == prev["split"]
                    and r["source_manifest_sha256"] == manifest["source_manifest_sha256"]
                    and r["native_prompt_sha256"] == prev["native_prompt_sha256"]
                    and r["native_event_sha256"] == prev["native_event_sha256"]
                    and json.loads(r["messages"][1]["content"])["profile"] == profile,
                    "Game split or scenario changed")
            if split == "dev_controls":
                require(r["training_ready"] is False and len(r["messages"]) == 2,
                        "Negative control entered supervised data")
                key = tuple(r["input_ids"])
            else:
                require(r["messages"][-1] == prev["messages"][-1] and
                        r["target_action"] == prev["target_action"], "Corrected target changed")
                key = check_row(r, split.upper(), baseline.game_inference.TOKENIZER_MANIFEST_SHA256)
            require(key not in seen, "Prompt collision across splits")
            seen.add(key)
        groups[split] = rows
    lengths = [len(r["input_ids"]) for r in groups["train"]]
    require(statistics.median(lengths) > 1536, "Larger-view median does not exceed old context cap")
    return groups["train"], groups["dev"], dict(profile=profile,
            dataset_manifest_sha256=sha(directory / "manifest.json"), train_count=N, dev_count=12,
            max_full_tokens=max(lengths), median_full_tokens=statistics.median(lengths),
            min_full_tokens=min(lengths), controls_excluded=4, source_files=source_hashes(),
            protocol_sha256=PROTOCOL_SHA, parent_adapter_sha256=baseline.PRIOR_EPOCH05_ADAPTER_SHA256,
            model_identity_sha256=baseline.game_inference.BASE_IDENTITY_SHA256,
            target_mapping_sha256=baseline.TARGET_MAPPING_SHA256, reset_adam=True, lr=LR, rank=16)


def order(rows, epoch):
    require(epoch in EPOCHS and len(rows) == N, "Wrong training epoch or row count")
    ordered = list(rows)
    random.Random(20261231 + epoch).shuffle(ordered)
    return ordered


def parent():
    frozen, _, _, _ = baseline.frozen()
    checkpoint, _, _ = baseline.candidate(baseline.PRIOR_RUN, 5)
    original_dev = qualify.STUDY_LOCAL / "datasets/tokenized-f8a50650-v2/dev.jsonl"
    require(sha(original_dev) == PARENT_DEV_SHA, "Original fixed-logit input changed")
    probe = shared.read_jsonl(original_dev)[0]
    require(checkpoint["development_rows"][0]["id"] == probe["id"]
            and checkpoint["optimizer_updates"] == 1950, "Wrong parent or fixed-logit row")
    return frozen, checkpoint, probe


def location(profile, epoch):
    return (RUN / f"epoch{epoch:02d}" if epoch else PRIVATE / "pilots" / profile)


def checkpoint(profile, epoch, verified):
    folder = location(profile, epoch)
    path = folder / "CANDIDATE.json"
    row = read(path)
    updates = epoch * N if epoch else 1
    require(row["epoch"] == epoch and row["profile"] == profile
            and row["optimizer_updates"] == updates and row["role"] == ("epoch" if epoch else "pilot")
            and row["protocol_sha256"] == sha(PROTOCOL) == PROTOCOL_SHA
            and row["parent_adapter_sha256"] == baseline.PRIOR_EPOCH05_ADAPTER_SHA256
            and row["dataset_manifest_sha256"] == sha(DATA / profile / "manifest.json")
            and row["target_mapping_sha256"] == baseline.TARGET_MAPPING_SHA256
            and row["model_identity_sha256"] == baseline.game_inference.BASE_IDENTITY_SHA256,
            "Wrong candidate or changed data")
    if epoch:
        manifest = RUN / "RUN_MANIFEST.json"
        require(row["run_manifest_sha256"] == sha(manifest) and
                read(manifest)["source_files"] == source_hashes(), "Run source or manifest drift")
    for field, rel in (("adapter", "adapters/adapters.safetensors"),
                       ("optimizer", "optimizer.safetensors"),
                       ("logit_reference", "LOGIT_REFERENCE.safetensors")):
        file = qualify.within_local(folder / rel)
        require(Path(row[field + "_path"]) == file and sha(file) == row[field + "_sha256"],
                "Checkpoint payload differs")
    require(sha(folder / "adapters/adapter_config.json") == row["adapter_config_sha256"],
            "Wrong LoRA configuration")
    if verified:
        proof = read(folder / "EPOCH_RELOAD_VERIFIED.json")
        require(proof["candidate_sha256"] == sha(path) and proof["status"] == "verified"
                and proof["optimizer_updates"] == 0 and proof["adam_step"] == updates
                and proof["adapter_values_exact"] is True and proof["adam_state_exact"] is True
                and proof["adapter_tensor_max_abs"] == 0 and 0 <= proof["fixed_token_logit_max_abs"] <= 1e-3
                and proof["adapter_sha256"] == row["adapter_sha256"]
                and proof["run_manifest_sha256"] == row["run_manifest_sha256"]
                and proof["epoch"] == epoch, "No matching fresh reload")
    return row


def verified_candidate(epoch: int) -> dict:
    require(type(epoch) is int and epoch in EPOCHS, "Only epochs 1 to 5 are evaluable")
    return checkpoint(read(RUN / "RUN_MANIFEST.json")["profile"], epoch, True)


@contextmanager
def model_stage(args, model_dir):
    before = compact.preflight()
    path = qualify.within_local(args.lease)
    lease = read(path)
    lease_hash = sha(path)
    require(path.is_relative_to(PRIVATE / "controllers")
            and (lease["mode"], lease["epoch"], lease["profile"]) == (args.mode, args.epoch, args.profile)
            and lease["protocol_sha256"] == PROTOCOL_SHA, "Stage lease mismatch")
    qualify.check_lease(path, model_dir, OWNER)
    claim = dict(schema=adapter.OWNER_SCHEMA, pid=os.getpid(), uid=os.getuid(),
                 role="large_v1_" + args.mode, nonce=secrets.token_hex(16), protocol_sha256=PROTOCOL_SHA)
    write(adapter.MODEL_LOCK, claim)
    def access():
        require(read(adapter.MODEL_LOCK) == claim and lease_hash == sha(path)
                and sha(PROTOCOL) == PROTOCOL_SHA, "Study owner or lease changed")
        qualify.check_lease(path, model_dir, OWNER)
        qualify.check_foreign_workloads()
    try:
        access()
        yield access, before
    finally:
        gc.collect()
        require(read(adapter.MODEL_LOCK) == claim, "Study owner changed")
        adapter.MODEL_LOCK.unlink()


def setup(frozen):
    model_dir = qualify.within_local(Path(frozen["model_dir"]))
    patch = qualify.within_local(Path(frozen["patch_file"]))
    identity = qualify.validate_identity(Path(frozen["identity_manifest"]), model_dir, patch)
    require(identity["manifest_sha256"] == baseline.game_inference.BASE_IDENTITY_SHA256 and
            identity["revision"] == "f8a506500fc92edbc677b9155bf561745b85d942", "Model drift")
    qualify.validate_ple_probe(qualify.STUDY_LOCAL / "qualification/tiny-ple-actual-8f1aa44-01/RESULT.json")
    return model_dir, adapter.prepare_runtime(patch)


def load_model(directory, rows):
    import mlx_lm
    model, tokenizer = mlx_lm.load(str(directory), lazy=False)
    for row in rows:
        qualify.validate_runtime_tokenizer(tokenizer, row)
    layers, targets, config, _ = adapter.setup_adapter(model, directory)
    require(targets["mapping_sha256"] == baseline.TARGET_MAPPING_SHA256
            and len(layers) == 40 and targets["expected_module_count"] == 310,
            "Wrong trainable layer mapping")
    return model, layers, config


def restore(model, optimizer, candidate, probe):
    result = shared.restore_epoch(model, optimizer, candidate, probe)
    require(result["adapter_values_exact"] and result["adam_state_exact"]
            and result["adam_step"] == candidate["optimizer_updates"]
            and result["fixed_token_logit_max_abs"] <= 1e-3, "Prior optimizer state differs")
    return result


def validate_tensors(tree, *, lora=False):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    values = tree_flatten(tree)
    if lora:
        require(len(values) == 620 and all(key.endswith((".lora_a", ".lora_b"))
                for key, _ in values), "Unexpected gradient or adapter inventory")
    # Materialize and reduce the finite flags before advancing the optimizer.
    require(values and bool(mx.all(mx.stack([mx.all(mx.isfinite(a)) for _, a in values])).item()),
            "Nonfinite training tensors")


def save(folder, model, optimizer, config, probe, audit, epoch, predecessor, restored, stats):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    model.eval()
    tensor, cfg = adapter.save_adapter(model, folder / "adapters", config,
                                      "Research5 larger public Game view, isolated from compact-v2")
    logits = folder / "LOGIT_REFERENCE.safetensors"
    mx.save_safetensors(str(logits), {"final_logits": adapter.fixed_logits(model, probe["input_ids"])})
    state_file = folder / "optimizer.safetensors"
    state = tree_flatten(optimizer.state, destination={})
    updates = N * epoch if epoch else 1
    shared.validate_adam_state_metadata(state, set(dict(tree_flatten(model.trainable_parameters()))), updates)
    mx.save_safetensors(str(state_file), state)
    record = dict(audit, schema="research5.large-v1.checkpoint.v1", role="epoch" if epoch else "pilot",
        epoch=epoch, optimizer_updates=updates, restored=restored, predecessor_adapter_sha256=predecessor["adapter_sha256"],
        run_manifest_sha256=sha(RUN / "RUN_MANIFEST.json") if epoch else None,
        adapter_path=str(tensor), adapter_sha256=sha(tensor), adapter_config_sha256=sha(cfg),
        optimizer_path=str(state_file), optimizer_sha256=sha(state_file),
        logit_reference_path=str(logits), logit_reference_sha256=sha(logits),
        statistics=stats, finished_utc=qualify.utc())
    require(record["adapter_sha256"] != predecessor["adapter_sha256"], "No adapter change")
    write(folder / "CANDIDATE.json", record)


def train_stage(args, rows, dev, audit, parent_state, parent_probe, directory, access):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    epoch = args.epoch or 0
    folder = location(args.profile, epoch)
    if not epoch and args.profile == "medium":
        error = read(location("rich", 0) / "FAILED.json")
        require(error["resource_failure"], "Medium requires an actual resource failure")
    if epoch:
        import eval_game
        require(eval_game.chosen()[0] == args.profile, "Training and evaluation views differ")
        pilot = checkpoint(args.profile, 0, True)
        require(pilot["source_files"] == audit["source_files"] and
                pilot["statistics"]["changed_blocks"] == 40, "Pilot source or layer count changed")
        manifest = dict(audit, epochs=5, pilot_sha256=sha(location(args.profile, 0)/"CANDIDATE.json"),
                        parent_candidate_sha256=baseline.PRIOR_EPOCH05_CANDIDATE_SHA256)
        if epoch == 1:
            eval_game.verified_summary("monitor", "anchor")
            require(not RUN.exists(), "Choose a new experiment directory")
            write(RUN / "RUN_MANIFEST.json", manifest)
        else:
            require(read(RUN / "RUN_MANIFEST.json") == manifest, "Trajectory changed")
            eval_game.verify_monitor(epoch-1)
    folder.mkdir(parents=True, exist_ok=False, mode=0o700)
    predecessor = parent_state if epoch <= 1 else verified_candidate(epoch-1)
    try:
        access()
        model, layers, config = load_model(directory, rows + dev)
        optimizer = optim.Adam(learning_rate=LR)
        restored = restore(model, optimizer, predecessor, parent_probe if epoch <= 1 else dev[0])
        if epoch <= 1:
            optimizer = optim.Adam(learning_rate=LR)
            require(int(optimizer.state["step"].item()) == 0, "New Adam has nonzero step")
        write(folder / "START.json", dict(epoch=epoch, profile=args.profile, restored=restored,
              initial_step=max(0, (epoch-1)*N), started_utc=qualify.utc()))
        ordered = order(rows, epoch) if epoch else [max(rows, key=lambda r: len(r["input_ids"]))]
        initial = {name: val + mx.zeros_like(val) for name, val in tree_flatten(model.trainable_parameters())
                   if name.endswith(".lora_b")}
        mx.eval(list(initial.values()))
        model.train()
        undo = qualify.enable_gradient_checkpointing(layers, ple_patch=True)
        losses = []
        started = time.monotonic()
        try:
            loss_and_grad = nn.value_and_grad(model, mlx_loss_full_reference)
            with (folder / "UPDATES.jsonl").open("x", encoding="utf-8") as log:
                for i, row in enumerate(ordered, 1):
                    access()
                    t = time.monotonic()
                    loss, grads = loss_and_grad(model, row["input_ids"], row["prompt_tokens"])
                    mx.eval(loss, grads)
                    value = float(loss.item())
                    require(math.isfinite(value), "Nonfinite loss")
                    validate_tensors(grads, lora=True)
                    access()
                    optimizer.update(model, grads)
                    mx.eval(model.trainable_parameters(), optimizer.state)
                    validate_tensors(model.trainable_parameters(), lora=True)
                    validate_tensors(optimizer.state)
                    step = int(optimizer.state["step"].item())
                    require(step == max(0, (epoch-1)*N)+i, "Adam step discontinuity")
                    losses.append(value)
                    print(json.dumps(dict(row=row["id"], step=step, loss=value,
                          tokens=len(row["input_ids"]), seconds=time.monotonic()-t,
                          memory=qualify.mlx_memory(mx)), allow_nan=False), file=log, flush=True)
                    del loss, grads
                    mx.clear_cache()
        finally:
            undo()
        changed = {int(qualify.LAYER_RE.search(name).group(1))
                   for name, val in tree_flatten(model.trainable_parameters())
                   if name in initial and bool(mx.any(initial[name] != val).item())}
        require(changed == set(range(40)), "Expected changes across all 40 blocks")
        stats = dict(changed_blocks=len(changed), updates=len(losses), loss_mean=statistics.mean(losses),
                     train_seconds=time.monotonic()-started, first_row=ordered[0]["id"],
                     update_log_sha256=sha(folder / "UPDATES.jsonl"), mlx_memory=qualify.mlx_memory(mx))
        if epoch:
            scored = shared.score_dev(model, dev, access)
            stats["dev_action_nll"] = sum(s["action_nll_sum"] for s in scored)/sum(s["action_tokens"] for s in scored)
            require(math.isfinite(stats["dev_action_nll"]), "Nonfinite DEV score")
        access()
        save(folder, model, optimizer, config, dev[0], audit, epoch, predecessor, restored, stats)
    except Exception as exc:
        reason = str(exc)
        write(folder / "FAILED.json", dict(error_type=type(exc).__name__, error=reason[:400],
            resource_failure=isinstance(exc, MemoryError) or any(term in reason.lower() for term in
            ("resource limit", "out of memory", "failed to allocate", "insufficient memory")),
            utc=qualify.utc()))
        raise


def verify_stage(args, rows, dev, audit, directory, access):
    import mlx.optimizers as optim
    epoch = args.epoch or 0
    folder = location(args.profile, epoch)
    candidate = checkpoint(args.profile, epoch, False)
    require(candidate["source_files"] == audit["source_files"] and
            candidate["statistics"]["update_log_sha256"] == sha(folder / "UPDATES.jsonl"),
            "Training evidence changed")
    access()
    inference = compact.fresh_reload_adapter(directory, folder / "adapters",
                Path(candidate["adapter_path"]), Path(candidate["logit_reference_path"]),
                dev[0]["input_ids"])
    access()
    model, _, _ = load_model(directory, rows + dev)
    proof = restore(model, optim.Adam(learning_rate=LR), candidate, dev[0])
    access()
    write(folder / "EPOCH_RELOAD_VERIFIED.json", dict(status="verified", epoch=epoch,
        candidate_sha256=sha(folder / "CANDIDATE.json"), adapter_sha256=candidate["adapter_sha256"],
        optimizer_updates=0, candidate_optimizer_updates=candidate["optimizer_updates"],
        run_manifest_sha256=candidate["run_manifest_sha256"], protocol_sha256=PROTOCOL_SHA,
        adapter_tensor_max_abs=inference["adapter_tensor_max_abs"],
        fixed_token_logit_max_abs=max(inference["fixed_token_logit_max_abs"], proof["fixed_token_logit_max_abs"]),
        adam_state_exact=proof["adam_state_exact"], adam_step=proof["adam_step"],
        adapter_values_exact=proof["adapter_values_exact"], inference_reload=inference,
        verified_utc=qualify.utc()))
    checkpoint(args.profile, epoch, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "pilot", "verify-pilot", "train", "verify"))
    parser.add_argument("--profile", choices=("rich", "medium"), required=True)
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--lease", type=Path)
    args = parser.parse_args()
    require((args.epoch in EPOCHS if args.mode in ("train", "verify") else args.epoch is None),
            "Incorrect stage/epoch")
    rows, dev, audit = dataset(args.profile)
    frozen, parent_state, parent_probe = parent()
    if args.mode == "audit":
        print(json.dumps(dict(audit, model_calls=0), sort_keys=True))
        return
    require(args.lease is not None, "Run via control.py")
    import eval_game
    eval_game.frozen()
    directory = qualify.within_local(Path(frozen["model_dir"]))
    with model_stage(args, directory) as (access, before):
        directory, runtime = setup(frozen)
        write(args.lease.parent / "ENVIRONMENT.json", dict(preflight=before, runtime=runtime,
              sources=audit["source_files"], dataset_sha256=audit["dataset_manifest_sha256"]))
        if args.mode in ("pilot", "train"):
            train_stage(args, rows, dev, audit, parent_state, parent_probe, directory, access)
        else:
            verify_stage(args, rows, dev, audit, directory, access)
        import mlx.core as mx
        gc.collect()
        mx.clear_cache()
        access()
    print(json.dumps(dict(mode=args.mode, epoch=args.epoch, profile=args.profile, status="complete")))


if __name__ == "__main__":
    main()
