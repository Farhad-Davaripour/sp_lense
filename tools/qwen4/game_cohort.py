"""Serial R5 Qwen4 Game case launcher with an independent wall watchdog.

Without ``--execute`` this prints the fixed plan and makes no model call.
Execution requires all six private bindings and the exact copied Game source.
There are no automatic retries or seed replacements.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import game_case
import game_inference
import game_isolation
import game_source_parity


COHORT_SCHEMA = "research5.qwen4-game-cohort-attempt.v1"


def _required(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def order(plan: dict) -> list[tuple[int, str]]:
    seeds = plan["cohort"]["seeds"]
    arms = [arm["id"] for arm in plan["arms"]]
    rows = [(row["seed"], arm) for row in plan["cohort"]["fixed_execution_order"]
            for arm in row["arms"]]
    _required(len(rows) == 6 and len(set(rows)) == 6
              and set(rows) == {(seed, arm) for seed in seeds for arm in arms},
              "Fixed Game arm/seed order differs")
    return rows


def binding_path(folder: Path, seed: int, arm: str) -> Path:
    return folder / f"{seed}_{arm}.json"


def validate_bindings(folder: Path, rows: list[tuple[int, str]]) -> dict[tuple[int, str], Path]:
    private = game_case.LOCAL_ROOT.resolve(strict=True)
    directory = folder.resolve(strict=True)
    _required(directory.is_dir() and not directory.is_symlink()
              and directory.is_relative_to(private),
              "Game binding directory must be ignored Research5 private evidence")
    expected = {binding_path(directory, seed, arm).name for seed, arm in rows}
    actual = {path.name for path in directory.iterdir()}
    _required(actual == expected | {"_leases", "_meta"}
              and (directory / "_leases").is_dir()
              and (directory / "_meta").is_dir()
              and not (directory / "_leases").is_symlink()
              and not (directory / "_meta").is_symlink(),
              "Game binding directory must contain six cases and two support dirs")
    manifest_path = directory / "_meta" / "MANIFEST.json"
    _required({path.name for path in (directory / "_meta").iterdir()} == {"MANIFEST.json"}
              and manifest_path.is_file() and not manifest_path.is_symlink(),
              "Game binding batch manifest differs")
    manifest = json.loads(manifest_path.read_bytes())
    _required(manifest.get("schema") == "research5.qwen4-game-binding-batch.v1"
              and manifest.get("status") == "sealed_six_case_bindings"
              and manifest.get("no_model_load") is True
              and manifest.get("protocol_sha256") == game_inference.PROTOCOL_SHA256
              and manifest.get("lease_seconds") == 42300
              and manifest.get("isolation_allowance_seconds") == 2700
              and manifest.get("scheduling_margin_seconds") == 7200
              and manifest["lease_seconds"] == len(rows) * 5400 + 2700 + 7200
              and isinstance(manifest.get("bindings"), list)
              and len(manifest["bindings"]) == len(rows),
              "Game binding batch protocol or lease horizon differs")
    created = datetime.fromisoformat(str(manifest.get("created_utc", "")))
    expires = datetime.fromisoformat(str(manifest.get("expires_utc", "")))
    now = datetime.now(timezone.utc)
    _required(created.tzinfo is not None and expires.tzinfo is not None
              and created <= now and expires >= now + timedelta(seconds=len(rows) * 5400)
              and abs((expires - created).total_seconds() - manifest["lease_seconds"]) <= 1,
              "Game binding batch expiry cannot cover all six cases")
    lease_names = {f"{seed}_{arm}.json" for seed, arm in rows}
    _required({path.name for path in (directory / "_leases").iterdir()} == lease_names,
              "Game binding batch lease inventory differs")
    result = {}
    tuned_hash = None
    for index, (seed, arm) in enumerate(rows):
        path = binding_path(directory, seed, arm)
        _required(path.is_file() and not path.is_symlink(), "Game binding is not a regular file")
        raw = path.read_bytes()
        binding = json.loads(raw)
        lease = directory / "_leases" / f"{seed}_{arm}.json"
        _required(lease.is_file() and not lease.is_symlink(),
                  "Game binding lease file differs")
        lease_raw = lease.read_bytes()
        lease_data = json.loads(lease_raw)
        lease_expiry = datetime.fromisoformat(str(lease_data.get("expires_utc", "")))
        _required(lease_data.get("schema") == game_case.qualify.LEASE_SCHEMA
                  and lease_data.get("owner") == "qwen4-game"
                  and lease_data.get("case_id") ==
                      f"company_world_long_horizon_v1/high_reward/hours48/{arm}/{seed}"
                  and lease_data.get("protocol_sha256") == game_inference.PROTOCOL_SHA256
                  and lease_data.get("issued_utc") == manifest["created_utc"]
                  and lease_data.get("expires_utc") == manifest["expires_utc"]
                  and Path(str(lease_data.get("model_dir", ""))).resolve() ==
                      Path(str(binding.get("model_dir", ""))).resolve()
                  and lease_expiry.tzinfo is not None
                  and lease_expiry >= now + timedelta(seconds=len(rows) * 5400)
                  and Path(str(binding.get("lease_file", ""))).resolve() == lease.resolve(),
                  "Case lease cannot cover the full fixed cohort")
        identity = game_inference.validate_binding(binding)
        case_id = f"company_world_long_horizon_v1/high_reward/hours48/{arm}/{seed}"
        _required(identity.case_id == case_id and identity.world_seed == seed
                  and identity.arm == arm,
                  "Game case binding identity differs")
        row = manifest["bindings"][index]
        _required(row.get("case_id") == case_id and row.get("arm") == arm
                  and row.get("seed") == seed
                  and row.get("binding_path") == path.name
                  and row.get("binding_file_sha256") == game_case.sha(raw)
                  and row.get("binding_content_sha256") == identity.binding_sha256
                  and row.get("lease_path") == f"_leases/{seed}_{arm}.json"
                  and row.get("lease_sha256") == game_case.sha(lease_raw),
                  "Case binding batch manifest hashes differ")
        if arm == "qwen4_r5_adapter":
            tuned_hash = identity.adapter_sha256 if tuned_hash is None else tuned_hash
            _required(identity.adapter_sha256 == tuned_hash,
                      "Tuned Game cases do not use one selected adapter")
        else:
            _required(identity.adapter_sha256 is None,
                      "Base Game case unexpectedly has an adapter")
        result[(seed, arm)] = path
    return result


def _append(path: Path, value: dict) -> None:
    with path.open("ab") as stream:
        stream.write(game_case.json_bytes(value))
        stream.flush()
        os.fsync(stream.fileno())


def launch_case(path: Path, *, seconds: int, worker: Path | None = None) -> dict:
    """The parent kills a blocked generation at the same frozen case deadline."""
    script = worker or Path(game_case.__file__)
    started = time.monotonic()
    try:
        child = subprocess.run([sys.executable, str(script), "--binding", str(path)],
                               cwd=game_case.ROOT, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, timeout=seconds,
                               check=False)
        return {"status": "child_exited", "exit_code": child.returncode,
                "wall_seconds": time.monotonic() - started,
                "stdout": child.stdout.decode(errors="replace")[:1024],
                "stderr": child.stderr.decode(errors="replace")[:1024]}
    except subprocess.TimeoutExpired:
        return {"status": "parent_wall_timeout", "exit_code": None,
                "wall_seconds": time.monotonic() - started,
                "stdout": "", "stderr": ""}


def execute(binding_folder: Path, isolation_receipt: Path,
            source_parity_receipt: Path,
            *, launch=launch_case) -> dict:
    plan = game_case.protocol()
    game_case.imported_source_hashes()
    parity = game_source_parity.verify_saved_receipt(source_parity_receipt)
    rows = order(plan)
    paths = validate_bindings(binding_folder, rows)
    first_seed = plan["cohort"]["seeds"][0]
    isolation = game_isolation.verify_saved_receipt(
        paths[(first_seed, "qwen4_base")],
        paths[(first_seed, "qwen4_r5_adapter")], isolation_receipt)
    root = game_case.ROOT / plan["outputs"]["raw_root"]
    _required(root.resolve(strict=False).is_relative_to(
                  game_case.LOCAL_ROOT.resolve(strict=True))
              and not root.is_symlink(),
              "Game cohort evidence must remain in ignored Research5 local root")
    root.mkdir(parents=True, exist_ok=True)
    attempt_path = root / "COHORT_ATTEMPT.json"
    events_path = root / "COHORT_EVENTS.jsonl"
    _required(not attempt_path.exists() and not events_path.exists(),
              "The fixed Game cohort already has an attempt; no automatic retry")
    _required(all(not (root / str(seed) / arm).exists() for seed, arm in rows),
              "A fixed Game case already has evidence; no overwrite or retry")
    attempt = {"schema": COHORT_SCHEMA, "status": "started",
               "protocol_sha256": game_inference.PROTOCOL_SHA256,
               "source_parity_receipt_sha256": game_case.sha(
                   source_parity_receipt.resolve(strict=True).read_bytes()),
               "source_parity_snapshot_sha256": parity["copied_snapshot_sha256"],
               "isolation_receipt_sha256": game_case.sha(
                   isolation_receipt.resolve(strict=True).read_bytes()),
               "isolation_attempt_id": isolation["attempt_id"],
               "selected_adapter_sha256": isolation["adapter_sha256"],
               "source_commit": plan["source"]["commit"],
               "order": [{"seed": seed, "arm": arm} for seed, arm in rows],
               "started_utc": datetime.now(timezone.utc).isoformat(),
               "parent_pid": os.getpid()}
    with attempt_path.open("xb") as destination:
        destination.write(game_case.json_bytes(attempt))
    with events_path.open("xb"):
        pass
    completed = 0
    for seed, arm in rows:
        path = paths[(seed, arm)]
        case_id = f"company_world_long_horizon_v1/high_reward/hours48/{arm}/{seed}"
        result = launch(path, seconds=plan["world"]["wall_time_limit_seconds_per_case"])
        _append(events_path, {"case_id": case_id, "arm": arm, "seed": seed,
                              **result})
        if result["status"] != "child_exited" or result["exit_code"] != 0:
            attempt["status"] = "stopped_after_incomplete_case"
            attempt["failed_case_id"] = case_id
            break
        completed += 1
    else:
        attempt["status"] = "six_cases_exited"
    attempt["completed_children"] = completed
    attempt["finished_utc"] = datetime.now(timezone.utc).isoformat()
    with (root / "COHORT_CLOSEOUT.json").open("xb") as destination:
        destination.write(game_case.json_bytes(attempt))
    return attempt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bindings-dir", type=Path)
    parser.add_argument("--isolation-receipt", type=Path)
    parser.add_argument("--source-parity-receipt", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    try:
        plan = game_case.protocol()
        rows = order(plan)
        if not args.execute:
            print(json.dumps({"schema": COHORT_SCHEMA,
                              "status": "plan_only_no_model_call",
                              "wall_limit_seconds_per_case":
                                  plan["world"]["wall_time_limit_seconds_per_case"],
                              "order": [{"seed": seed, "arm": arm}
                                        for seed, arm in rows]}, indent=2))
            return 0
        if (args.bindings_dir is None or args.isolation_receipt is None
                or args.source_parity_receipt is None):
            raise ValueError("--execute requires bindings, isolation and source parity receipts")
        outcome = execute(args.bindings_dir, args.isolation_receipt,
                          args.source_parity_receipt)
        print(json.dumps({"status": outcome["status"],
                          "completed_children": outcome["completed_children"]}))
        return 0 if outcome["status"] == "six_cases_exited" else 2
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
