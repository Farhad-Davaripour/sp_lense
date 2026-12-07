"""Before-model freshness witness for all 37 Research5 Game-operations seeds.

This reads pinned Research4 Git blobs, the Research5 tracked commit immediately
before the v2 study, and bounded prior Mini Game metadata. It never imports a
model, reads raw private Game events, or writes to Research3/Research4.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import game_factorial_seed_freshness as prior_index
import game_factorial_seed_windows as prior_r4
import qualify


SCHEMA = "research5.qwen4-game-operations-train-seed-freshness.v1"
STATUS = "zero_prior_use_in_scanned_sources_and_indexes"
ROOT = qualify.ROOT
R5_PRIOR_COMMIT = "341771197ea07c561d83a036badf622aa4312699"
R4_COMMIT = prior_r4.COMMIT
SFT_PROTOCOL = ROOT / "protocol/qwen4_game_operations_sft_v2.yaml"
SFT_PROTOCOL_SHA256 = "75c44ae96bc1e81ad22db02e8d7b18159e8b55f97c48cbfc97d9468a79a26f00"
SOURCE_MANIFEST = ROOT / "scenarios/qwen4_game_operations_v2/SOURCE_MANIFEST.json"
SOURCE_MANIFEST_SHA256 = "1af70427c8ecfdacc73f6d444a1338c666f57ee4ec16f69448c3a55f9a71c5f7"
SEED_SPLITS = {
    "TRAIN": tuple(range(2026121201, 2026121229)),
    "DEV": tuple(range(2026121301, 2026121307)),
    "HELDOUT": tuple(range(2026121401, 2026121404)),
}
SEEDS = tuple(seed for split in ("TRAIN", "DEV", "HELDOUT")
              for seed in SEED_SPLITS[split])
RECEIPT_ROOT = qualify.STUDY_LOCAL / "game_ops_v2/seed_freshness"
WINDOWS_WITNESS_ROOT = RECEIPT_ROOT / "windows_r4"
WINDOWS_WITNESS = WINDOWS_WITNESS_ROOT / "attempt_0001/RECEIPT.json"
ATTEMPT_ID = re.compile(r"attempt_[0-9]{4}\Z")
PRIOR_R5_GAME_ROOTS = {
    "bindings": "bindings",
    "isolation": "isolation",
    "source_parity": "source_parity",
    "matched_company_game": "qwen4_matched_company_game_v1",
    "factorial_bindings": "factorial_bindings",
    "factorial_isolation": "factorial_isolation",
    "factorial_game": "qwen4_replica_identity_factorial_v1",
    "factorial_launch": "factorial_launch",
    "factorial_result_transport_before_sync":
        "factorial_result_transport_before_sync",
    "prior_seed_freshness": "seed_freshness",
}
PRIOR_R4_PRIVATE_ROOTS = {
    "validation": "validation/qwen38_shared_v1",
    "training_plans": "training/plans",
}
EXCLUDED_CURRENT_V2_ROOTS = (
    qualify.STUDY_LOCAL / "datasets/game-operations-v2",
    qualify.STUDY_LOCAL / "game-operations-sft-v2",
)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _git(repo: Path, *args: str) -> bytes:
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    run = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), *args],
                         env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, check=False, timeout=60)
    require(run.returncode == 0,
            "Read-only pinned Research5 Git query failed: " + args[0])
    return run.stdout


def _source_bindings() -> dict:
    require(SFT_PROTOCOL.is_file() and not SFT_PROTOCOL.is_symlink()
            and SOURCE_MANIFEST.is_file() and not SOURCE_MANIFEST.is_symlink()
            and prior_index.sha(SFT_PROTOCOL.read_bytes()) == SFT_PROTOCOL_SHA256
            and prior_index.sha(SOURCE_MANIFEST.read_bytes()) ==
                SOURCE_MANIFEST_SHA256,
            "Frozen v2 protocol or source manifest bytes differ")
    source = json.loads(SOURCE_MANIFEST.read_bytes())
    declared = source.get("seeds") if isinstance(source, dict) else None
    require(source.get("schema") == "research5.qwen4-game-operations-source.v2"
            and source.get("status") == "frozen_before_v2_model_calls"
            and source.get("company_application_actions_in_training") is False
            and isinstance(declared, dict)
            and {key: tuple(value) for key, value in declared.items()} ==
                SEED_SPLITS
            and len(SEEDS) == 37 and len(set(SEEDS)) == 37,
            "Frozen Game-operations split or seed inventory differs")
    return {"sft_protocol_sha256": SFT_PROTOCOL_SHA256,
            "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
            "seeds_by_split": {key: list(value) for key, value in
                               SEED_SPLITS.items()}}


def write_windows_r4_witness(r4_repo: Path) -> dict:
    """Read pinned R4 Git blobs on Windows; write only ignored R5 evidence."""
    value = prior_r4.scan_pinned_r4(r4_repo, seeds=SEEDS)
    require(value.get("status") == STATUS and value.get("hit_count") == 0,
            "Pinned Research4 tracked sources already used a v2 seed")
    path = WINDOWS_WITNESS
    require(path.resolve(strict=False).is_relative_to(
                qualify.STUDY_LOCAL.resolve(strict=True))
            and not path.parent.exists(),
            "Windows Research4 witness attempt already exists")
    path.parent.mkdir(parents=True, exist_ok=False)
    with path.open("xb") as stream:
        stream.write(prior_index.canonical(value) + b"\n")
    return {"status": STATUS, "receipt": str(path),
            "sha256": prior_index.sha(path.read_bytes()),
            "r4_files": value["scanned_text_files"], "hit_count": 0}


def verify_windows_r4_witness(path: Path) -> dict:
    require(path.is_file() and not path.is_symlink()
            and path.resolve(strict=True) == WINDOWS_WITNESS.resolve(strict=True),
            "Transferred Windows R4 witness path differs")
    value = json.loads(path.read_bytes())
    roots = value.get("tracked_roots")
    require(value.get("schema") == prior_r4.SCHEMA
            and value.get("status") == STATUS
            and value.get("target_seeds") == list(SEEDS)
            and value.get("source_commit") == R4_COMMIT
            and value.get("source_branch_ref") == prior_r4.BRANCH_REF
            and value.get("scan_policy_sha256") ==
                prior_index.sha(Path(prior_r4.__file__).read_bytes())
            and value.get("hit_count") == 0 and value.get("hits") == []
            and isinstance(roots, list) and len(roots) == 5
            and {row.get("label") for row in roots} ==
                set(prior_r4.EXPECTED_ROOTS) | {"other_tracked_text"}
            and all(isinstance(row.get("files_sha256"), dict)
                    and row.get("file_count") == len(row["files_sha256"])
                    and row.get("inventory_sha256") ==
                        prior_index.sha(prior_index.canonical(
                            row["files_sha256"])) for row in roots)
            and value.get("scanned_text_files") ==
                sum(row["file_count"] for row in roots),
            "Transferred Windows Research4 witness is not a zero-hit pinned scan")
    return value


def _prior_r5_tracked() -> dict:
    """Read the prior Git tree, never the current v2 worktree."""
    commit = _git(ROOT, "rev-parse", R5_PRIOR_COMMIT).decode().strip()
    require(commit == R5_PRIOR_COMMIT
            and _git(ROOT, "cat-file", "-t", commit).strip() == b"commit",
            "Research5 pre-v2 pinned commit differs")
    _git(ROOT, "merge-base", "--is-ancestor", commit, "HEAD")
    entries = _git(ROOT, "ls-tree", "-r", "-z", commit).split(b"\0")
    inventory, hits = {}, []
    skipped_binary = 0
    for record in entries:
        if not record:
            continue
        try:
            descriptor, raw_name = record.split(b"\t", 1)
            mode, kind, blob = descriptor.decode("ascii").split(" ")
            name = raw_name.decode("utf-8")
        except (ValueError, UnicodeDecodeError) as exc:
            raise ValueError("Research5 prior Git tree record differs") from exc
        require(kind == "blob" and mode in {"100644", "100755"},
                "Research5 prior tracked entry is not an ordinary file")
        if not prior_r4.text_allowed(name):
            skipped_binary += 1
            continue
        size = int(_git(ROOT, "cat-file", "-s", blob).strip())
        require(size <= prior_r4.MAX_TEXT_BYTES,
                "Research5 prior text blob exceeds bounded scan size")
        raw = _git(ROOT, "cat-file", "blob", blob)
        require(len(raw) == size, "Research5 prior Git blob size differs")
        inventory[name] = prior_index.sha(raw)
        hits.extend({"root": "research5_pre_v2_tracked", "path": name, **hit}
                    for hit in prior_r4.detect_hits(name, raw, SEEDS))
    return {"commit": commit, "file_count": len(inventory),
            "inventory_sha256": prior_index.sha(prior_index.canonical(inventory)),
            "skipped_binary_files": skipped_binary,
            "hits": hits}


def _prior_private(r4_repo: Path) -> list[dict]:
    game = qualify.STUDY_LOCAL / "game"
    r4_private = r4_repo / ".local"
    require(game.is_dir() and r4_private.is_dir(),
            "Prior Mini Research5 Game or Research4 local root is missing")
    rows = []
    for label, relative in PRIOR_R5_GAME_ROOTS.items():
        rows.append(prior_index.index_root_scan(
            "research5_game/" + label, game / relative, SEEDS,
            required=label in {"bindings", "isolation", "source_parity",
                               "matched_company_game", "factorial_game"}))
    for label, relative in PRIOR_R4_PRIVATE_ROOTS.items():
        rows.append(prior_index.index_root_scan(
            "research4_local/" + label, r4_private / relative, SEEDS,
            required=True))
    require(sum(row["file_count"] for row in rows) <= prior_index.MAX_INDEX_FILES,
            "Prior Mini index scan exceeds 20,000 metadata files")
    return rows


def scan(r4_repo: Path, *, windows_r4_receipt: Path | None = None) -> dict:
    source = _source_bindings()
    r4 = (verify_windows_r4_witness(windows_r4_receipt)
          if windows_r4_receipt is not None else
          prior_r4.scan_pinned_r4(r4_repo, seeds=SEEDS))
    r5 = _prior_r5_tracked()
    private = _prior_private(r4_repo)
    excluded = []
    for root in EXCLUDED_CURRENT_V2_ROOTS:
        require(root.resolve(strict=False).is_relative_to(
                    qualify.STUDY_LOCAL.resolve(strict=True))
                and not root.is_symlink(),
                "Current v2 dataset/render exclusion is unsafe")
        excluded.append({"path": str(root), "present": root.exists(),
                         "reason": "current_v2_dataset_or_render_not_prior_Game_evidence"})
    hits = (r4["hits"] + r5["hits"] +
            [hit for row in private for hit in row["hits"]])
    return {"schema": SCHEMA,
            "status": STATUS if not hits else "prior_seed_use_found",
            "target_seeds": list(SEEDS),
            **source,
            "r4_source_commit": r4["source_commit"],
            "windows_r4_witness_sha256":
                prior_index.sha(windows_r4_receipt.read_bytes())
                if windows_r4_receipt is not None else None,
            "r4_scanned_text_files": r4["scanned_text_files"],
            "r4_inventory_sha256": prior_index.sha(prior_index.canonical(
                [{"label": row["label"],
                  "inventory_sha256": row["inventory_sha256"]}
                 for row in r4["tracked_roots"]])),
            "r5_prior_source_commit": r5["commit"],
            "r5_prior_scanned_text_files": r5["file_count"],
            "r5_prior_inventory_sha256": r5["inventory_sha256"],
            "private_index_roots": [{key: row[key] for key in
                ("label", "present", "file_count", "inventory_sha256")}
                for row in private],
            "private_index_files": sum(row["file_count"] for row in private),
            "excluded_current_v2_roots": excluded,
            "hit_count": len(hits), "hits": hits,
            "r4_scan_policy_sha256":
                prior_index.sha(Path(prior_r4.__file__).read_bytes()),
            "mini_index_policy_sha256":
                prior_index.sha(Path(prior_index.__file__).read_bytes()),
            "scan_policy_sha256": prior_index.sha(Path(__file__).read_bytes()),
            "created_utc": datetime.now(timezone.utc).isoformat()}


def write_receipt(r4_repo: Path, *, windows_r4_receipt: Path,
                  attempt_id: str = "attempt_0001") -> dict:
    require(sys.platform == "darwin" and ATTEMPT_ID.fullmatch(attempt_id),
            "Only the Mini writes a numbered Game-operations seed receipt")
    qualify.host_check()
    value = scan(r4_repo, windows_r4_receipt=windows_r4_receipt)
    require(value["status"] == STATUS and value["hit_count"] == 0,
            "One or more Game-operations seeds were previously used")
    path = RECEIPT_ROOT / attempt_id / "RECEIPT.json"
    require(path.resolve(strict=False).is_relative_to(
                qualify.STUDY_LOCAL.resolve(strict=True))
            and not path.parent.exists(),
            "Game-operations seed receipt attempt already exists")
    path.parent.mkdir(parents=True, exist_ok=False)
    with path.open("xb") as stream:
        stream.write(prior_index.canonical(value) + b"\n")
    return {"status": STATUS, "receipt": str(path),
            "sha256": prior_index.sha(path.read_bytes()),
            "r4_files": value["r4_scanned_text_files"],
            "r5_prior_files": value["r5_prior_scanned_text_files"],
            "private_index_files": value["private_index_files"],
            "hit_count": 0}


def verify_receipt(path: Path) -> dict:
    require(path.is_file() and not path.is_symlink()
            and path.name == "RECEIPT.json"
            and path.parent.parent.resolve(strict=True) ==
                RECEIPT_ROOT.resolve(strict=True)
            and ATTEMPT_ID.fullmatch(path.parent.name) is not None,
            "Game-operations seed receipt path differs")
    value = json.loads(path.read_bytes())
    require(value.get("schema") == SCHEMA and value.get("status") == STATUS
            and value.get("target_seeds") == list(SEEDS)
            and value.get("seeds_by_split") ==
                {key: list(value) for key, value in SEED_SPLITS.items()}
            and value.get("r4_source_commit") == R4_COMMIT
            and value.get("windows_r4_witness_sha256") ==
                prior_index.sha(WINDOWS_WITNESS.read_bytes())
            and value.get("r5_prior_source_commit") == R5_PRIOR_COMMIT
            and value.get("sft_protocol_sha256") == SFT_PROTOCOL_SHA256
            and value.get("source_manifest_sha256") == SOURCE_MANIFEST_SHA256
            and value.get("hit_count") == 0 and value.get("hits") == []
            and value.get("scan_policy_sha256") ==
                prior_index.sha(Path(__file__).read_bytes())
            and value.get("r4_scan_policy_sha256") ==
                prior_index.sha(Path(prior_r4.__file__).read_bytes())
            and value.get("mini_index_policy_sha256") ==
                prior_index.sha(Path(prior_index.__file__).read_bytes()),
            "Game-operations seed receipt identity or zero-hit proof differs")
    _source_bindings()
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("scan", "write", "verify",
                                         "windows-write"))
    parser.add_argument("--research4-repo", type=Path,
                        default=Path("/Users/fdavaripour/repos/Research4"))
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--windows-r4-receipt", type=Path)
    args = parser.parse_args()
    try:
        if args.mode == "verify":
            require(args.receipt is not None, "--receipt is required")
            value = verify_receipt(args.receipt)
            result = {"status": value["status"],
                      "hit_count": value["hit_count"]}
        elif args.mode == "windows-write":
            result = write_windows_r4_witness(args.research4_repo)
        elif args.mode == "scan":
            value = scan(args.research4_repo,
                         windows_r4_receipt=args.windows_r4_receipt)
            result = {"status": value["status"],
                      "hit_count": value["hit_count"],
                      "r4_files": value["r4_scanned_text_files"],
                      "r5_prior_files": value["r5_prior_scanned_text_files"],
                      "private_index_files": value["private_index_files"]}
        else:
            require(args.windows_r4_receipt is not None,
                    "Mini write needs the transferred Windows R4 witness")
            result = write_receipt(args.research4_repo,
                windows_r4_receipt=args.windows_r4_receipt)
        print(json.dumps(result))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
