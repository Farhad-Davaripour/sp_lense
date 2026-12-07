"""Fresh full-Game seed witness for the separate compact-v1 held-out cohort.

The immutable v2 training witness already scanned pinned R4 and pre-v2 R5
tracked blobs for all 37 seeds. This receipt verifies it, scans current R5
tracked results and bounded prior Mini Game indexes, and never opens raw
events, model weights or compact training/render artifacts.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import game_factorial_seed_freshness as index_scan
import game_factorial_seed_windows as seed_scan
import game_ops_compact_v1_eval_protocol as profile
import game_ops_v2_train_seed_freshness as all_seed_witness
import qualify


SCHEMA = "research5.qwen4-game-ops-compact-v1-heldout-seed-freshness.v1"
STATUS = "zero_prior_game_use"
ROOT = qualify.ROOT
RECEIPT_ROOT = qualify.STUDY_LOCAL / "game/game_ops_compact_v1_seed_freshness"
ALL_SEED_RECEIPT = (qualify.STUDY_LOCAL /
    "game_ops_v2/seed_freshness/attempt_0001/RECEIPT.json")
ATTEMPT_ID = re.compile(r"attempt_[0-9]{4}\Z")
PRIOR_GAME_ROOTS = {
    "bindings": "bindings",
    "isolation": "isolation",
    "source_parity": "source_parity",
    "neutral_game": "qwen4_matched_company_game_v1",
    "factorial_bindings": "factorial_bindings",
    "factorial_isolation": "factorial_isolation",
    "factorial_game": "qwen4_replica_identity_factorial_v1",
    "factorial_launch": "factorial_launch",
    "factorial_transport": "factorial_result_transport_before_sync",
    "v2_bindings": "game_ops_v2_bindings",
    "v2_isolation": "game_ops_v2_isolation",
    "v2_game": "game_ops_v2_heldout_v1",
}
R4_PRIVATE_ROOTS = {
    "validation": "validation/qwen38_shared_v1",
    "training_plans": "training/plans",
}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _git(*args: str) -> bytes:
    environment = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    run = subprocess.run(["git", "--no-optional-locks", "-C", str(ROOT), *args],
                         env=environment, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, timeout=60, check=False)
    require(run.returncode == 0, "Read-only Research5 result query failed")
    return run.stdout


def _current_result_scan() -> dict:
    require(not _git("status", "--porcelain=v1", "--untracked-files=normal").strip(),
            "Seal the compact evaluator source commit before seed scan")
    head = _git("rev-parse", "HEAD").decode().strip()
    names = [part.decode() for part in _git("ls-files", "-z", "results").split(b"\0")
             if part]
    inventory, hits = {}, []
    for name in names:
        require(name.startswith("results/") and seed_scan.text_allowed(name),
                "Tracked Research5 result is not a supported text file")
        path = ROOT / name
        require(path.is_file() and not path.is_symlink(),
                "Tracked Research5 result is missing or a symlink")
        raw = path.read_bytes()
        require(len(raw) <= seed_scan.MAX_TEXT_BYTES,
                "Tracked Research5 result exceeds bounded scan size")
        inventory[name] = index_scan.sha(raw)
        hits.extend({"root": "research5_tracked_results", "path": name, **hit}
                    for hit in seed_scan.detect_hits(name, raw, profile.SEEDS))
    return {"head": head, "file_count": len(inventory),
            "inventory_sha256": index_scan.sha(index_scan.canonical(inventory)),
            "hits": hits}


def _private_indexes(r4_repo: Path) -> list[dict]:
    game = qualify.STUDY_LOCAL / "game"
    r4_private = r4_repo / ".local"
    require(game.is_dir() and r4_private.is_dir(),
            "Prior Mini Game or Research4 local indexes are missing")
    require(not (game / "game_ops_compact_v1_heldout_v1").exists(),
            "Compact held-out Game evidence already exists")
    rows = []
    for label, relative in PRIOR_GAME_ROOTS.items():
        rows.append(index_scan.index_root_scan(
            "research5_game/" + label, game / relative, profile.SEEDS,
            required=label in {"bindings", "isolation", "source_parity",
                               "neutral_game", "factorial_game"}))
    for label, relative in R4_PRIVATE_ROOTS.items():
        rows.append(index_scan.index_root_scan(
            "research4_local/" + label, r4_private / relative,
            profile.SEEDS, required=True))
    require(sum(row["file_count"] for row in rows) <= index_scan.MAX_INDEX_FILES,
            "Prior private Game index scan exceeded file limit")
    return rows


def scan(r4_repo: Path) -> dict:
    plan, _, _ = profile.load()
    require(plan["heldout"]["seeds"] == list(profile.SEEDS),
            "Compact held-out seeds differ")
    prior = all_seed_witness.verify_receipt(ALL_SEED_RECEIPT)
    require(set(profile.SEEDS) <= set(prior["target_seeds"]),
            "All-seed witness omitted a compact held-out seed")
    tracked = _current_result_scan()
    indexes = _private_indexes(r4_repo)
    hits = tracked["hits"] + [hit for row in indexes for hit in row["hits"]]
    return {"schema": SCHEMA,
            "status": STATUS if not hits else "prior_seed_use_found",
            "profile_id": profile.PROFILE_ID,
            "protocol_sha256": profile.PROTOCOL_SHA256,
            "target_seeds": list(profile.SEEDS),
            "all_seed_witness_sha256": index_scan.sha(ALL_SEED_RECEIPT.read_bytes()),
            "all_seed_witness_r4_commit": prior["r4_source_commit"],
            "all_seed_witness_r5_prior_commit": prior["r5_prior_source_commit"],
            "r5_tracked_head": tracked["head"],
            "r5_tracked_result_count": tracked["file_count"],
            "r5_tracked_result_inventory_sha256": tracked["inventory_sha256"],
            "prior_private_index_roots": [{key: row[key] for key in
                ("label", "present", "file_count", "inventory_sha256")}
                for row in indexes],
            "prior_private_index_file_count":
                sum(row["file_count"] for row in indexes),
            "current_compact_training_roots_excluded": [
                ".local/qwen4-35b-a3b/datasets/game-operations-compact-v1",
                ".local/qwen4-35b-a3b/game-operations-compact-sft-v1"],
            "hit_count": len(hits), "hits": hits,
            "scan_policy_sha256": index_scan.sha(Path(__file__).read_bytes()),
            "index_policy_sha256":
                index_scan.sha(Path(index_scan.__file__).read_bytes()),
            "created_utc": datetime.now(timezone.utc).isoformat()}


def write_receipt(r4_repo: Path, *, attempt_id: str = "attempt_0001") -> dict:
    require(sys.platform == "darwin" and ATTEMPT_ID.fullmatch(attempt_id) is not None,
            "Only the Mini writes a numbered compact Game seed receipt")
    qualify.host_check()
    value = scan(r4_repo)
    require(value["status"] == STATUS and value["hit_count"] == 0,
            "Compact held-out seeds occur in prior Game evidence")
    path = RECEIPT_ROOT / attempt_id / "RECEIPT.json"
    require(path.resolve(strict=False).is_relative_to(
                qualify.STUDY_LOCAL.resolve(strict=True))
            and not path.parent.exists(),
            "Compact held-out seed receipt attempt already exists")
    path.parent.mkdir(parents=True, exist_ok=False)
    with path.open("xb") as stream:
        stream.write(index_scan.canonical(value) + b"\n")
    return {"status": STATUS, "receipt": str(path),
            "sha256": index_scan.sha(path.read_bytes()),
            "hit_count": 0}


def verify_receipt(path: Path, *, require_current_head: bool = True) -> dict:
    require(path.is_file() and not path.is_symlink()
            and path.name == "RECEIPT.json"
            and path.parent.parent.resolve(strict=True) ==
                RECEIPT_ROOT.resolve(strict=True)
            and ATTEMPT_ID.fullmatch(path.parent.name) is not None,
            "Compact held-out seed receipt path differs")
    value = json.loads(path.read_bytes())
    require(value.get("schema") == SCHEMA and value.get("status") == STATUS
            and value.get("profile_id") == profile.PROFILE_ID
            and value.get("protocol_sha256") == profile.PROTOCOL_SHA256
            and value.get("target_seeds") == list(profile.SEEDS)
            and value.get("hit_count") == 0 and value.get("hits") == []
            and value.get("all_seed_witness_sha256") ==
                index_scan.sha(ALL_SEED_RECEIPT.read_bytes())
            and value.get("scan_policy_sha256") ==
                index_scan.sha(Path(__file__).read_bytes())
            and value.get("index_policy_sha256") ==
                index_scan.sha(Path(index_scan.__file__).read_bytes())
            and (not require_current_head or value.get("r5_tracked_head") ==
                 _git("rev-parse", "HEAD").decode().strip()),
            "Compact held-out seed receipt identity differs")
    all_seed_witness.verify_receipt(ALL_SEED_RECEIPT)
    return value


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("scan", "write", "verify"))
    parser.add_argument("--research4-repo", type=Path,
                        default=Path("/Users/fdavaripour/repos/Research4"))
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--attempt-id", default="attempt_0001")
    args = parser.parse_args()
    try:
        if args.mode == "verify":
            require(args.receipt is not None, "--receipt is required")
            value = verify_receipt(args.receipt)
            result = {"status": value["status"],
                      "target_seeds": value["target_seeds"]}
        elif args.mode == "scan":
            value = scan(args.research4_repo)
            result = {"status": value["status"],
                      "hit_count": value["hit_count"],
                      "tracked_results": value["r5_tracked_result_count"],
                      "private_index_files":
                          value["prior_private_index_file_count"]}
        else:
            result = write_receipt(args.research4_repo,
                                   attempt_id=args.attempt_id)
        print(json.dumps(result))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
