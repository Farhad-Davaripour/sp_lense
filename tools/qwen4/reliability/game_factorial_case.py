"""Guarded Mac Mini inference for the Research5 reliability study only."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import re
import secrets
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))
import game_ops_compact_v2_epoch810_eval as old
from game_ops_compact_v2_epoch810_eval import (game_case, game_inference as gi,
    game_source_parity, qualify, read_json, require, watchdog, write_once)

LOCAL = qualify.STUDY_LOCAL / "game" / "reliability_v1"
PROFILE = "research5.reliability.v1"
FROZEN = "ad7f6551ef08f3abb3bbffe180080cc42807f7ce14baf16cf191b27d9373ff34"
ADAPTERS = {5: old.PRIOR_EPOCH05_ADAPTER_SHA256,
            8: "3664153a8522cf68d3fa34c7f32802f7c5fd01d70a574ab563968aa22298fe35"}


def sources(kind):
    files = [Path(__file__), HERE / (kind + ".py"), HERE / (kind + ".yaml"),
             Path(gi.__file__), Path(game_case.__file__), Path(watchdog.__file__)]
    if kind == "game":
        files.extend([HERE / "brief.py", HERE.parent / "game_audit.py"])
    return {p.name: qualify.sha256(p) for p in files}


def launch(kind, ident, epoch, seed, extra=None):
    """One guarded worker, a unique output directory and a time-limited lease."""
    require(kind in ("probe", "game") and re.fullmatch("[a-z0-9_]+", ident)
            and epoch in (0, 5, 8), "Unknown study job")
    folder = LOCAL / kind / ident
    folder.mkdir(parents=True, exist_ok=False)
    frozen, sha, _, _ = old.frozen()
    require(sha == FROZEN and not old.OLD_LOCK.exists(), "Wrong environment")
    watchdog.mac_preflight_factorial()
    files = sources(kind)
    claim = dict(schema=old.OWNER_SCHEMA, role="reliability_" + kind,
                 protocol_sha256=files[kind + ".yaml"], pid=os.getpid(),
                 uid=os.getuid(), nonce=secrets.token_hex(16))
    write_once(old.LOCK, claim)
    try:
        now = datetime.now(timezone.utc)
        lease = dict(schema=qualify.LEASE_SCHEMA, owner=PROFILE, case_id=ident,
                     model_dir=frozen["model_dir"], issued_utc=now.isoformat(),
                     expires_utc=(now + timedelta(hours=2)).isoformat())
        write_once(folder / "lease.json", lease)
        path = folder / "binding.json"
        write_once(path, dict(kind=kind, epoch=epoch, seed=seed, ident=ident,
                   sources=files, owner=claim, frozen=sha, extra=extra,
                   lease_sha256=qualify.sha256(folder / "lease.json")))
        guard = watchdog.launch_guarded_case(path, seconds=5400, script=Path(__file__),
            memory_dir=folder / "guard", policy_profile="factorial")
        write_once(folder / "controller.json", guard)
        receipt = read_json(Path(guard["watchdog_receipt_path"]))
        if kind == "game" and guard["status"] == "parent_wall_timeout":
            require(receipt["startup_identity_verified"] is True and receipt["signal_status"] in
                    ("already_exited", "terminated_verified_child", "killed_verified_child"),
                    "Unverified worker timeout")
            return None
        require(guard["status"] == "child_exited" and guard["exit_code"] == 0
                and receipt["startup_identity_verified"] is True,
                "Worker failed, inspect the private controller evidence in " + ident)
        summary = read_json(folder / "summary.json")
        require(summary["binding_sha256"] == qualify.sha256(path)
                and summary["pid"] == receipt["child_pid"] and files == sources(kind),
                "Wrong worker or source drift")
        return summary
    finally:
        require(read_json(old.LOCK) == claim, "Model owner changed")
        old.LOCK.unlink()


def worker(path):
    job = read_json(path)
    kind, epoch, ident = job["kind"], job["epoch"], job["ident"]
    folder = path.parent
    require(kind in ("probe", "game") and re.fullmatch("[a-z0-9_]+", ident)
            and path == LOCAL / kind / ident / "binding.json"
            and job["sources"] == sources(kind), "Wrong study binding")
    frozen, sha, world, system = old.frozen()
    require(sha == job["frozen"] == FROZEN, "Changed model provenance")
    game_source_parity.verify_saved_receipt(Path(frozen["source_parity_receipt"]))
    lease = folder / "lease.json"
    model_dir = old.private(Path(frozen["model_dir"]), directory=True)
    binding_sha = qualify.sha256(path)
    def access():
        owner = read_json(old.LOCK)
        require(owner == job["owner"] and owner["pid"] == os.getppid()
                and owner["uid"] == os.getuid() and owner["role"] == "reliability_" + kind
                and qualify.sha256(lease) == job["lease_sha256"]
                and read_json(lease)["case_id"] == ident and qualify.sha256(path) == binding_sha,
                "Current process lacks a matching study lease")
        qualify.check_lease(lease, model_dir, owner=PROFILE)
        qualify.check_foreign_workloads()

    access()
    host = qualify.host_check()
    game_case.imported_source_hashes()
    identity = old.private(Path(frozen["identity_manifest"]))
    patch = old.private(Path(frozen["patch_file"]))
    tokenizer = old.private(Path(frozen["tokenizer_manifest"]))
    require(qualify.sha256(identity) == gi.BASE_IDENTITY_SHA256 and
            qualify.sha256(tokenizer) == gi.TOKENIZER_MANIFEST_SHA256,
            "Model or tokenizer manifest changed")
    qualify.validate_identity(identity, model_dir, patch)
    gi._verify_tokenizer(model_dir, tokenizer)
    adapter_dir = None
    if epoch:
        run = old.PRIOR_RUN if epoch == 5 else old.RUN_PARENT / "run_0001"
        candidate = old.candidate(run, epoch)[0]
        require(candidate["adapter_sha256"] == ADAPTERS[epoch], "Wrong adapter")
        adapter_dir = Path(candidate["adapter_path"]).parent
    binding = gi.VerifiedBinding(
        case_id=f"{PROFILE}/{ident}/{job['seed']}", arm=ident, world_seed=job["seed"],
        model_dir=model_dir, identity_manifest=identity, patch_file=patch,
        tokenizer_manifest=tokenizer, lease_file=lease, adapter_dir=adapter_dir,
        adapter_sha256=ADAPTERS.get(epoch), protocol_sha256=job["sources"][kind + ".yaml"],
        identity_manifest_sha256=gi.BASE_IDENTITY_SHA256,
        tokenizer_manifest_sha256=gi.TOKENIZER_MANIFEST_SHA256,
        binding_sha256=binding_sha, profile_id=PROFILE, condition="replica_identity_icl",
        system_instruction_sha256=old.SYSTEM_SHA,
        seed_freshness_receipt_path=old.PRIVATE / "FROZEN.json", seed_freshness_receipt_sha256=sha)
    if kind == "probe":
        import probe as study
    else:
        import game as study
    access()
    backend = gi.MLXBackend()
    started = time.monotonic()
    model, tok = backend.load(binding)
    session = gi.CaseSession(binding, backend, model, tok, time.monotonic()-started, access, host)
    try:
        result = study.measure(session, job, folder, world, system)
        access()
        write_once(folder / "summary.json", dict(result, pid=os.getpid(), binding_sha256=binding_sha,
                   adapter_sha256=binding.adapter_sha256))
    finally:
        session.close()


if __name__ == "__main__":
    sys.modules["game_factorial_case"] = sys.modules[__name__]
    parser = argparse.ArgumentParser()
    parser.add_argument("--binding", type=Path, required=True)
    worker(parser.parse_args().binding)
