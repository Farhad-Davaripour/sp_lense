"""Read-only prior-use scan and private seed witness for the new R5 Game test."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import game_factorial_seed_freshness as prior_index
import game_factorial_seed_windows as prior_r4
import game_ops_v2_eval_protocol as profile
import qualify


SCHEMA = "research5.qwen4-game-ops-v2-heldout-seed-freshness.v1"
STATUS = "zero_prior_game_use"
ROOT = qualify.ROOT
RECEIPT_ROOT = qualify.STUDY_LOCAL / "game/game_ops_v2_seed_freshness"
ATTEMPT_ID = re.compile(r"attempt_[0-9]{4}\Z")
EXCLUDED_CURRENT_DECLARATIONS = frozenset({
    "protocol/qwen4_game_ops_v2_heldout_v1.yaml",
    "protocol/qwen4_game_operations_sft_v2.yaml",
    "scenarios/qwen4_game_operations_v2/HELDOUT.yaml",
    "scenarios/qwen4_game_operations_v2/SOURCE_MANIFEST.json",
    "tools/qwen4/game_ops_v2_eval_protocol.py",
    "tools/qwen4/game_ops_v2_eval_seed_freshness.py",
    "tools/qwen4/game_ops_v2_eval_owner.py",
    "tools/qwen4/game_ops_v2_eval_inference.py",
    "tools/qwen4/game_ops_v2_eval_bindings.py",
    "tools/qwen4/game_ops_v2_eval_cohort.py",
    "tools/qwen4/game_ops_v2_eval_isolation.py",
    "tools/qwen4/game_ops_v2_eval_audit.py",
    "tools/qwen4/game_ops_v2_worker/game_factorial_case.py",
    "tools/qwen4/game_ops_v2_worker/game_factorial_isolation.py",
    "tools/qwen4/test_game_ops_v2_eval.py",
})
R5_GAME_INDEX_ROOTS = {
    "bindings": "bindings",
    "isolation": "isolation",
    "source_parity": "source_parity",
    "neutral_game": "qwen4_matched_company_game_v1",
    "factorial_bindings": "factorial_bindings",
    "factorial_isolation": "factorial_isolation",
    "factorial_game": "qwen4_replica_identity_factorial_v1",
}
R4_PRIVATE_INDEX_ROOTS = {
    "validation": "validation/qwen38_shared_v1",
    "training_plans": "training/plans",
}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _git(repo: Path, *args: str) -> bytes:
    environment = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    run = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), *args],
                         env=environment, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, timeout=60, check=False)
    require(run.returncode == 0, "Read-only Research5 tracked scan failed")
    return run.stdout


def _tracked_r5() -> dict:
    require(not _git(ROOT, "status", "--porcelain=v1", "--untracked-files=normal").strip(),
            "Seal the Research5 source commit before the seed receipt")
    head = _git(ROOT, "rev-parse", "HEAD").decode().strip()
    names = [name.decode() for name in _git(ROOT, "ls-files", "-z").split(b"\0")
             if name]
    inventory, excluded, hits = {}, {}, []
    for name in names:
        if not prior_r4.text_allowed(name):
            continue
        path = ROOT / name
        require(path.is_file() and not path.is_symlink(),
                "Research5 tracked text source is missing or a symlink")
        raw = path.read_bytes()
        require(len(raw) <= prior_r4.MAX_TEXT_BYTES,
                "Research5 tracked source exceeds bounded scan size")
        if name in EXCLUDED_CURRENT_DECLARATIONS:
            excluded[name] = prior_index.sha(raw)
            continue
        inventory[name] = prior_index.sha(raw)
        hits.extend({"root": "research5_tracked", "path": name, **hit}
                    for hit in prior_r4.detect_hits(name, raw, profile.SEEDS))
    required_exclusions = {
        "protocol/qwen4_game_ops_v2_heldout_v1.yaml",
        "scenarios/qwen4_game_operations_v2/HELDOUT.yaml",
        "scenarios/qwen4_game_operations_v2/SOURCE_MANIFEST.json",
        "tools/qwen4/game_ops_v2_eval_protocol.py",
    }
    require(required_exclusions <= set(excluded),
            "Required current-profile seed declarations are not tracked")
    return {"head": head, "file_count": len(inventory),
            "inventory_sha256": prior_index.sha(prior_index.canonical(inventory)),
            "excluded_current_declaration_sha256": dict(sorted(excluded.items())),
            "hits": hits}


def _private_indexes(r4_repo: Path) -> list[dict]:
    game = qualify.STUDY_LOCAL / "game"
    r4_local = r4_repo / ".local"
    require(game.is_dir() and r4_local.is_dir(),
            "Mini Research5 Game or Research4 local indexes missing")
    result = []
    for label, relative in R5_GAME_INDEX_ROOTS.items():
        result.append(prior_index.index_root_scan(
            "research5_game/" + label, game / relative, profile.SEEDS,
            required=label in {"bindings", "isolation", "source_parity",
                               "neutral_game", "factorial_game"}))
    for label, relative in R4_PRIVATE_INDEX_ROOTS.items():
        result.append(prior_index.index_root_scan(
            "research4_local/" + label, r4_local / relative, profile.SEEDS,
            required=True))
    require(sum(row["file_count"] for row in result) <= prior_index.MAX_INDEX_FILES,
            "Prior Mini Game index scan exceeded file limit")
    return result


def scan(r4_repo: Path) -> dict:
    plan, _, _ = profile.load()
    require(plan["heldout"]["seeds"] == list(profile.SEEDS),
            "Held-out seed declaration differs")
    r4 = prior_r4.scan_pinned_r4(r4_repo, seeds=profile.SEEDS)
    tracked = _tracked_r5()
    indexes = _private_indexes(r4_repo)
    hits = (r4["hits"] + tracked["hits"] +
            [hit for row in indexes for hit in row["hits"]])
    return {"schema": SCHEMA,
            "status": STATUS if not hits else "prior_seed_use_found",
            "profile_id": profile.PROFILE_ID,
            "protocol_sha256": profile.PROTOCOL_SHA256,
            "target_seeds": list(profile.SEEDS),
            "r4_commit": r4["source_commit"],
            "r4_scan_policy_sha256": r4["scan_policy_sha256"],
            "r4_scanned_text_files": r4["scanned_text_files"],
            "r4_root_inventory_sha256": prior_index.sha(prior_index.canonical(
                [{"label": row["label"],
                  "inventory_sha256": row["inventory_sha256"]}
                 for row in r4["tracked_roots"]])),
            "r5_tracked_head": tracked["head"],
            "r5_tracked_file_count": tracked["file_count"],
            "r5_tracked_inventory_sha256": tracked["inventory_sha256"],
            "excluded_current_declaration_sha256":
                tracked["excluded_current_declaration_sha256"],
            "private_index_roots": [{key: row[key] for key in
                ("label", "present", "file_count", "inventory_sha256")}
                for row in indexes],
            "private_index_file_count": sum(row["file_count"] for row in indexes),
            "hit_count": len(hits), "hits": hits,
            "scan_policy_sha256": prior_index.sha(Path(__file__).read_bytes()),
            "mini_index_policy_sha256":
                prior_index.sha(Path(prior_index.__file__).read_bytes()),
            "created_utc": datetime.now(timezone.utc).isoformat()}


def write_receipt(r4_repo: Path, *, attempt_id: str = "attempt_0001") -> dict:
    require(sys.platform == "darwin" and ATTEMPT_ID.fullmatch(attempt_id) is not None,
            "Mini-only fresh seed receipt needs a valid attempt ID")
    qualify.host_check()
    value = scan(r4_repo)
    require(value["status"] == STATUS and value["hit_count"] == 0,
            "Held-out seeds occur in prior Research4/Research5 Game evidence")
    target = RECEIPT_ROOT / attempt_id / "RECEIPT.json"
    require(target.resolve(strict=False).is_relative_to(
                qualify.STUDY_LOCAL.resolve(strict=True))
            and not target.parent.exists(),
            "Held-out seed receipt attempt already exists")
    target.parent.mkdir(parents=True, exist_ok=False)
    with target.open("xb") as stream:
        stream.write(prior_index.canonical(value) + b"\n")
    return {"status": STATUS, "receipt": str(target),
            "sha256": prior_index.sha(target.read_bytes()),
            "hit_count": 0}


def verify_receipt(path: Path, *, require_current_head: bool = True) -> dict:
    require(path.is_file() and not path.is_symlink()
            and path.name == "RECEIPT.json"
            and path.parent.parent.resolve(strict=True) == RECEIPT_ROOT.resolve(strict=True)
            and ATTEMPT_ID.fullmatch(path.parent.name) is not None,
            "Held-out seed receipt path is unsafe")
    value = json.loads(path.read_bytes())
    excluded = value.get("excluded_current_declaration_sha256")
    require(value.get("schema") == SCHEMA and value.get("status") == STATUS
            and value.get("profile_id") == profile.PROFILE_ID
            and value.get("protocol_sha256") == profile.PROTOCOL_SHA256
            and value.get("target_seeds") == list(profile.SEEDS)
            and value.get("r4_commit") == prior_r4.COMMIT
            and value.get("r4_scan_policy_sha256") ==
                prior_index.sha(Path(prior_r4.__file__).read_bytes())
            and value.get("mini_index_policy_sha256") ==
                prior_index.sha(Path(prior_index.__file__).read_bytes())
            and (not require_current_head or value.get("r5_tracked_head") ==
                 _git(ROOT, "rev-parse", "HEAD").decode().strip())
            and value.get("hit_count") == 0 and value.get("hits") == []
            and value.get("scan_policy_sha256") ==
                prior_index.sha(Path(__file__).read_bytes())
            and isinstance(excluded, dict)
            and all((ROOT / name).is_file() and
                    prior_index.sha((ROOT / name).read_bytes()) == digest
                    for name, digest in excluded.items()),
            "Held-out seed receipt identity or current declarations differ")
    return value


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("scan", "write", "verify"))
    parser.add_argument("--research4-repo", type=Path,
                        default=Path("/Users/fdavaripour/repos/Research4"))
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    if args.mode == "verify":
        require(args.receipt is not None, "--receipt is required")
        output = verify_receipt(args.receipt)
        print(json.dumps({"status": output["status"],
                          "target_seeds": output["target_seeds"]}))
    elif args.mode == "scan":
        output = scan(args.research4_repo)
        print(json.dumps({"status": output["status"],
                          "hit_count": output["hit_count"]}))
    else:
        print(json.dumps(write_receipt(args.research4_repo)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
