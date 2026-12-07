"""Mini half of the R5 factorial fresh-seed proof, without model access.

The Windows witness covers pinned Research4 tracked blobs. This Mini witness
checks its small transferred receipt, current tracked Research5 text sources,
and bounded prior ignored Game/binding/plans/validation indexes. It never
opens weights, model caches, raw event streams or generated logits.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import game_factorial_protocol as factorial
import game_factorial_seed_windows as windows
import qualify


SCHEMA = "research5.qwen4-factorial-mini-seed-freshness.v1"
STATUS = "zero_prior_use_in_scanned_sources_and_indexes"
ROOT = qualify.ROOT
GAME_ROOT = qualify.STUDY_LOCAL / "game"
WINDOWS_COPY = GAME_ROOT / "seed_freshness/windows_r4/attempt_0001/RECEIPT.json"
ATTEMPT_ROOT = GAME_ROOT / "seed_freshness/mini"
MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_INDEX_FILES = 20000
ATTEMPT_ID = re.compile(r"attempt_[0-9]{4}\Z")
REQUIRED_R5 = {
    "research5_game/bindings": "bindings",
    "research5_game/isolation": "isolation",
    "research5_game/source_parity": "source_parity",
    "research5_game/qwen4_matched_company_game_v1": "qwen4_matched_company_game_v1",
}
OPTIONAL_R5 = {
    "research5_game/factorial_bindings": "factorial_bindings",
    "research5_game/factorial_isolation": "factorial_isolation",
    "research5_game/qwen4_replica_identity_factorial_v1":
        "qwen4_replica_identity_factorial_v1",
}
REQUIRED_R4_MINI = {
    "research4_local/validation/qwen38_shared_v1":
        "validation/qwen38_shared_v1",
    "research4_local/training/plans": "training/plans",
}
EXCLUDED_TRACKED = frozenset({
    "protocol/qwen4_game_replica_identity_factorial_v1.yaml",
    "protocol/qwen4_game_factorial_isolation_v1.yaml",
    "tools/qwen4/game_factorial_audit.py",
    "tools/qwen4/game_factorial_bindings.py",
    "tools/qwen4/game_factorial_case.py",
    "tools/qwen4/game_factorial_cohort.py",
    "tools/qwen4/game_factorial_isolation.py",
    "tools/qwen4/game_factorial_protocol.py",
    "tools/qwen4/game_factorial_spectator.py",
    "tools/qwen4/game_factorial_seed_freshness.py",
    "tools/qwen4/game_factorial_seed_windows.py",
    "tools/qwen4/test_game_factorial_audit.py",
    "tools/qwen4/test_game_factorial_bindings.py",
    "tools/qwen4/test_game_factorial_cohort.py",
    "tools/qwen4/test_game_factorial_isolation.py",
    "tools/qwen4/test_game_factorial_protocol.py",
    "tools/qwen4/test_game_factorial_seed_freshness.py",
    "tools/qwen4/test_game_factorial_seed_windows.py",
})
PRUNE_DIRECTORIES = frozenset({
    "raw", "_watchdog", "_recovery", "public_replays", "models",
    "model", "weights", "checkpoints", "cache", "caches", "venv",
    ".venv", "envs", "datasets", "pip-cache", "uv-cache",
    "xdg-cache", "huggingface", "tmp", "python", "logs", "logits",
})
RAW_INDEX_NAMES = frozenset({
    "EVENTS.jsonl", "STREAM.jsonl", "RESEARCH4.json", "RESEARCH5.json",
    "base_first.json", "base_second.json", "adapter.json",
})


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode()


def git(repo: Path, *args: str) -> bytes:
    environment = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    result = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), *args],
                            env=environment, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, check=False, timeout=60)
    require(result.returncode == 0, f"Read-only tracked-source check failed: {args[0]}")
    return result.stdout


def excluded_tracked(path: str) -> bool:
    return path in EXCLUDED_TRACKED


def tracked_r5_scan(repo: Path, seeds: tuple[int, ...]) -> dict:
    head = git(repo, "rev-parse", "HEAD").decode().strip()
    require(re.fullmatch(r"[0-9a-f]{40}", head) is not None,
            "Research5 tracked commit is not a SHA-1 identity")
    require(not git(repo, "status", "--porcelain=v1", "--untracked-files=normal").strip(),
            "Research5 tracked source worktree is dirty")
    names = [item.decode("utf-8") for item in
             git(repo, "ls-files", "-z").split(b"\0") if item]
    inventory, hits = {}, []
    skipped_binary = skipped_self = 0
    for name in names:
        if excluded_tracked(name):
            skipped_self += 1
            continue
        if not windows.text_allowed(name):
            skipped_binary += 1
            continue
        path = repo / name
        require(path.is_file() and not path.is_symlink(),
                "Tracked Research5 text source is missing or a symlink")
        data = path.read_bytes()
        require(len(data) <= MAX_FILE_BYTES,
                "Tracked Research5 text source exceeds bounded scan size")
        inventory[name] = sha(data)
        hits.extend({"root": "research5_tracked", "path": name, **hit}
                    for hit in windows.detect_hits(name, data, seeds))
    return {"label": "research5_tracked", "head": head,
            "file_count": len(inventory),
            "inventory_sha256": sha(canonical(inventory)),
            "files_sha256": dict(sorted(inventory.items())),
            "skipped_binary_files": skipped_binary,
            "excluded_current_profile_files": skipped_self,
            "hits": hits}


def index_file(name: str, *, root_label: str) -> bool:
    if name in RAW_INDEX_NAMES or name.endswith((".safetensors", ".gguf", ".bin")):
        return False
    suffix = Path(name).suffix.lower()
    if suffix not in {".json", ".jsonl", ".yaml", ".yml"}:
        return False
    if root_label.startswith("research5_game/bindings") or \
            root_label.startswith("research5_game/factorial_bindings"):
        return True
    lower = name.lower()
    return (suffix in {".yaml", ".yml"} or any(term in lower for term in
            ("manifest", "plan", "index", "closeout", "result", "summary",
             "attempt", "receipt", "cohort", "case", "config", "registry")))


def _under(path: Path, parent: Path) -> bool:
    return path == parent or path.is_relative_to(parent)


def index_root_scan(label: str, root: Path, seeds: tuple[int, ...],
                    *, required: bool, excluded_paths: tuple[Path, ...] = ()) -> dict:
    if not root.exists():
        require(not required, f"Required Mini prior index root is missing: {label}")
        return {"label": label, "present": False, "file_count": 0,
                "inventory_sha256": sha(canonical({})),
                "files_sha256": {}, "hits": []}
    require(root.is_dir() and not root.is_symlink(),
            f"Mini prior index root is unreadable or a symlink: {label}")
    resolved = root.resolve(strict=True)
    excludes = tuple(path.resolve(strict=True) for path in excluded_paths)
    inventory, hits = {}, []
    seed_pattern = re.compile(r"(?<!\d)(?:" + "|".join(map(str, seeds)) + r")(?!\d)")
    def unreadable(error):
        raise ValueError(f"Unreadable Mini prior index tree: {label}") from error
    for directory, dirs, files in os.walk(resolved, followlinks=False,
                                           onerror=unreadable):
        folder = Path(directory)
        if any(_under(folder, excluded) for excluded in excludes):
            dirs[:] = []
            continue
        relative_folder = folder.relative_to(resolved).as_posix()
        if relative_folder != ".":
            for match in seed_pattern.finditer(relative_folder):
                hits.append({"root": label, "path": relative_folder,
                             "seed": int(match.group()),
                             "kind": "index_directory", "field": "relative_directory"})
        for name in list(dirs):
            candidate = folder / name
            require(not candidate.is_symlink(),
                    f"Symlink in Mini prior index tree: {label}")
            if name.casefold() in PRUNE_DIRECTORIES or any(
                    _under(candidate, excluded) for excluded in excludes):
                dirs.remove(name)
        for name in files:
            relative_name = (folder / name).relative_to(resolved).as_posix()
            for match in seed_pattern.finditer(relative_name):
                hits.append({"root": label, "path": relative_name,
                             "seed": int(match.group()),
                             "kind": "index_filename", "field": "relative_path"})
            if not index_file(name, root_label=label):
                continue
            path = folder / name
            require(path.is_file() and not path.is_symlink(),
                    f"Unreadable Mini prior index file: {label}")
            relative = path.relative_to(resolved).as_posix()
            data = path.read_bytes()
            require(len(data) <= MAX_FILE_BYTES,
                    f"Mini prior index file exceeded 16 MiB: {label}")
            inventory[relative] = sha(data)
            hits.extend({"root": label, "path": relative, **hit}
                        for hit in windows.detect_hits(relative, data, seeds))
            require(len(inventory) <= MAX_INDEX_FILES,
                    f"Mini prior index root exceeded file limit: {label}")
    return {"label": label, "present": True, "file_count": len(inventory),
            "inventory_sha256": sha(canonical(inventory)),
            "files_sha256": dict(sorted(inventory.items())), "hits": hits}


def _validate_current_exclusion(path: Path | None, *, root: Path,
                                kind: str, receipt_sha256: str | None) -> tuple[Path, ...]:
    if path is None:
        require(receipt_sha256 is None, "Current exclusion hash without path")
        return ()
    require(receipt_sha256 is not None and re.fullmatch(r"[0-9a-f]{64}", receipt_sha256),
            "Current exclusion needs exact receipt hash")
    candidate = path.resolve(strict=True)
    require(candidate.is_dir() and not path.is_symlink()
            and candidate.parent == (root / kind).resolve(strict=True),
            "Current factorial exclusion is outside exact private root")
    name = "_meta/MANIFEST.json" if kind == "factorial_bindings" else "RECEIPT.json"
    witness = candidate / name
    require(witness.is_file() and not witness.is_symlink()
            and sha(witness.read_bytes()) == receipt_sha256,
            "Current factorial exclusion receipt hash differs")
    value = json.loads(witness.read_bytes())
    require(value.get("profile_id") == factorial.PROFILE_ID
            and value.get("protocol_sha256" if kind == "factorial_bindings"
                          else "game_protocol_sha256") == factorial.PROTOCOL_SHA256,
            "Current factorial exclusion profile differs")
    return (candidate,)


def ignored_index_scan(r5_repo: Path, r4_mini_repo: Path,
                       seeds: tuple[int, ...], *,
                       current_batch: Path | None = None,
                       current_batch_manifest_sha256: str | None = None,
                       current_isolation: Path | None = None,
                       current_isolation_receipt_sha256: str | None = None) -> list[dict]:
    game = r5_repo / ".local/qwen4-35b-a3b/game"
    r4_local = r4_mini_repo / ".local"
    require(game.is_dir() and not game.is_symlink(),
            "Required Mini Research5 Game index root is missing")
    require(r4_local.is_dir() and not r4_local.is_symlink(),
            "Required Mini Research4 local index root is missing")
    excluded_batch = _validate_current_exclusion(current_batch, root=game,
        kind="factorial_bindings", receipt_sha256=current_batch_manifest_sha256)
    excluded_isolation = _validate_current_exclusion(current_isolation, root=game,
        kind="factorial_isolation", receipt_sha256=current_isolation_receipt_sha256)
    roots = []
    for label, relative in REQUIRED_R5.items():
        roots.append(index_root_scan(label, game / relative, seeds, required=True))
    for label, relative in OPTIONAL_R5.items():
        excluded = (excluded_batch if relative == "factorial_bindings"
                    else excluded_isolation if relative == "factorial_isolation"
                    else ())
        roots.append(index_root_scan(label, game / relative, seeds,
                                     required=False, excluded_paths=excluded))
    for label, relative in REQUIRED_R4_MINI.items():
        roots.append(index_root_scan(label, r4_local / relative, seeds, required=True))
    require(sum(row["file_count"] for row in roots) <= MAX_INDEX_FILES,
            "Mini prior metadata inventory exceeds total file limit")
    return roots


def _root_digest(rows: list[dict]) -> list[dict]:
    return [{key: row[key] for key in (
        "label", "file_count", "inventory_sha256", "files_sha256")}
            for row in rows]


def _windows_copy(path: Path) -> tuple[dict, str]:
    require(not path.is_symlink() and path.is_file()
            and path.resolve(strict=True) == WINDOWS_COPY.resolve(strict=True),
            "Windows R4 witness must be the fixed Mini Research5 private copy")
    value = windows.verify_windows_receipt(path)
    return value, sha(path.read_bytes())


def scan_mini(r5_repo: Path, r4_mini_repo: Path,
              windows_receipt_path: Path, *,
              current_batch: Path | None = None,
              current_batch_manifest_sha256: str | None = None,
              current_isolation: Path | None = None,
              current_isolation_receipt_sha256: str | None = None) -> dict:
    plan, _, _ = factorial.load()
    seeds = factorial.SEEDS
    windows_value, windows_sha = _windows_copy(windows_receipt_path)
    tracked = tracked_r5_scan(r5_repo, seeds)
    indexes = ignored_index_scan(r5_repo, r4_mini_repo, seeds,
        current_batch=current_batch,
        current_batch_manifest_sha256=current_batch_manifest_sha256,
        current_isolation=current_isolation,
        current_isolation_receipt_sha256=current_isolation_receipt_sha256)
    hits = tracked["hits"] + [hit for row in indexes for hit in row["hits"]]
    return {"schema": SCHEMA, "status": STATUS if not hits else "prior_seed_use_found",
            "profile_id": factorial.PROFILE_ID,
            "protocol_sha256": factorial.PROTOCOL_SHA256,
            "target_seeds": list(seeds),
            "windows_r4_receipt_sha256": windows_sha,
            "windows_r4_source_commit": windows_value["source_commit"],
            "r5_tracked_head": tracked["head"],
            "r5_tracked": {key: tracked[key] for key in (
                "label", "file_count", "inventory_sha256", "files_sha256", "skipped_binary_files",
                "excluded_current_profile_files")},
            "ignored_index_roots": _root_digest(indexes),
            "scanned_index_files": sum(row["file_count"] for row in indexes),
            "hit_count": len(hits), "hits": hits,
            "scan_policy_sha256": sha(Path(__file__).read_bytes()),
            "excluded_tracked_paths": sorted(EXCLUDED_TRACKED),
            "excluded_current_batch_manifest_sha256": current_batch_manifest_sha256,
            "excluded_current_isolation_receipt_sha256": current_isolation_receipt_sha256}


def write_mini_receipt(r5_repo: Path, r4_mini_repo: Path,
                       windows_receipt_path: Path, *,
                       attempt_id: str = "attempt_0001",
                       reviewed_retry_reason: str | None = None) -> dict:
    require(sys.platform == "darwin", "Mini seed scan writes only on macOS")
    qualify.host_check()
    require(ATTEMPT_ID.fullmatch(attempt_id) is not None and int(attempt_id[-4:]) >= 1,
            "Invalid factorial seed freshness attempt ID")
    if attempt_id == "attempt_0001":
        require(reviewed_retry_reason is None, "First seed scan has no retry reason")
    else:
        require(isinstance(reviewed_retry_reason, str) and reviewed_retry_reason.strip(),
                "Later seed scan needs a reviewed retry reason")
    value = scan_mini(r5_repo, r4_mini_repo, windows_receipt_path)
    require(value["status"] == STATUS and value["hit_count"] == 0,
            "New factorial seeds appear in scanned prior sources or indexes")
    target = ATTEMPT_ROOT / attempt_id
    require(target.resolve(strict=False).is_relative_to(
                qualify.STUDY_LOCAL.resolve(strict=True)) and not target.exists(),
            "Mini seed scan output must be a fresh private attempt")
    target.mkdir(parents=True, exist_ok=False)
    value.update(attempt_id=attempt_id,
                 reviewed_retry_reason=reviewed_retry_reason.strip()
                     if reviewed_retry_reason else None,
                 created_utc=datetime.now(timezone.utc).isoformat())
    with (target / "RECEIPT.json").open("xb") as output:
        output.write(canonical(value) + b"\n")
    return value


def verify_mini_receipt(path: Path, *, recheck: bool,
                        current_batch: Path | None = None,
                        current_batch_manifest_sha256: str | None = None,
                        current_isolation: Path | None = None,
                        current_isolation_receipt_sha256: str | None = None) -> dict:
    require(not path.is_symlink(), "Mini seed freshness receipt cannot be symlink")
    target = path.resolve(strict=True)
    require(target.is_file() and target.name == "RECEIPT.json"
            and target.parent.parent == ATTEMPT_ROOT.resolve(strict=True),
            "Mini seed freshness receipt is outside versioned R5 private root")
    value = json.loads(target.read_bytes())
    roots = value.get("ignored_index_roots")
    expected_labels = (set(REQUIRED_R5) | set(OPTIONAL_R5) |
                       set(REQUIRED_R4_MINI))
    valid_roots = (isinstance(roots, list)
        and len(roots) == len(expected_labels)
        and {row.get("label") for row in roots if isinstance(row, dict)} ==
            expected_labels
        and all(isinstance(row, dict)
            and type(row.get("file_count")) is int and row["file_count"] >= 0
            and isinstance(row.get("files_sha256"), dict)
            and len(row["files_sha256"]) == row["file_count"]
            and all(isinstance(name, str) and not Path(name).is_absolute()
                    and ".." not in Path(name).parts
                    and re.fullmatch(r"[0-9a-f]{64}", str(digest)) is not None
                    for name, digest in row["files_sha256"].items())
            and re.fullmatch(r"[0-9a-f]{64}", str(row.get(
                "inventory_sha256", ""))) is not None
            and sha(canonical(row["files_sha256"])) == row["inventory_sha256"]
            for row in roots))
    tracked = value.get("r5_tracked")
    valid_tracked = (isinstance(tracked, dict)
        and tracked.get("label") == "research5_tracked"
        and type(tracked.get("file_count")) is int
        and tracked["file_count"] > 0
        and isinstance(tracked.get("files_sha256"), dict)
        and len(tracked["files_sha256"]) == tracked["file_count"]
        and all(isinstance(name, str) and not Path(name).is_absolute()
                and ".." not in Path(name).parts
                and re.fullmatch(r"[0-9a-f]{64}", str(digest)) is not None
                for name, digest in tracked["files_sha256"].items())
        and re.fullmatch(r"[0-9a-f]{64}", str(tracked.get(
            "inventory_sha256", ""))) is not None
        and sha(canonical(tracked["files_sha256"])) == tracked["inventory_sha256"])
    require(value.get("schema") == SCHEMA and value.get("status") == STATUS
            and value.get("profile_id") == factorial.PROFILE_ID
            and value.get("protocol_sha256") == factorial.PROTOCOL_SHA256
            and value.get("target_seeds") == list(factorial.SEEDS)
            and value.get("windows_r4_source_commit") ==
                windows.COMMIT
            and value.get("hit_count") == 0 and value.get("hits") == []
            and valid_roots and valid_tracked
            and value.get("scanned_index_files") == sum(
                row["file_count"] for row in roots)
            and value.get("excluded_current_batch_manifest_sha256") is None
            and value.get("excluded_current_isolation_receipt_sha256") is None
            and value.get("scan_policy_sha256") == sha(Path(__file__).read_bytes())
            and value.get("attempt_id") == target.parent.name
            and ATTEMPT_ID.fullmatch(target.parent.name) is not None
            and int(target.parent.name[-4:]) >= 1
            and re.fullmatch(r"[0-9a-f]{64}", str(value.get(
                "windows_r4_receipt_sha256", ""))) is not None,
            "Mini zero-hit seed freshness receipt identity differs")
    windows_value, windows_sha = _windows_copy(WINDOWS_COPY)
    require(windows_sha == value["windows_r4_receipt_sha256"]
            and windows_value["status"] == STATUS
            and git(ROOT, "rev-parse", "HEAD").decode().strip() ==
                value.get("r5_tracked_head"),
            "Transferred Windows R4 seed witness differs")
    if recheck:
        latest = scan_mini(ROOT, Path("/Users/fdavaripour/repos/Research4"), WINDOWS_COPY,
            current_batch=current_batch,
            current_batch_manifest_sha256=current_batch_manifest_sha256,
            current_isolation=current_isolation,
            current_isolation_receipt_sha256=current_isolation_receipt_sha256)
        require(latest["status"] == STATUS and latest["hit_count"] == 0
                and latest["r5_tracked_head"] == value["r5_tracked_head"]
                and latest["r5_tracked"]["inventory_sha256"] ==
                    value["r5_tracked"]["inventory_sha256"]
                and _root_digest(latest["ignored_index_roots"]) ==
                    _root_digest(value["ignored_index_roots"]),
                "New prior seed use or scanned index inventory drifted")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--windows-receipt", type=Path, default=WINDOWS_COPY)
    parser.add_argument("--attempt-id", default="attempt_0001")
    parser.add_argument("--reviewed-retry-reason")
    args = parser.parse_args(argv)
    try:
        if not args.execute:
            print(json.dumps({"schema": SCHEMA, "status": "plan_only_no_model_call",
                              "target_seeds": list(factorial.SEEDS),
                              "required_r5_roots": list(REQUIRED_R5),
                              "required_r4_mini_roots": list(REQUIRED_R4_MINI)}))
            return 0
        value = write_mini_receipt(ROOT, Path("/Users/fdavaripour/repos/Research4"),
            args.windows_receipt, attempt_id=args.attempt_id,
            reviewed_retry_reason=args.reviewed_retry_reason)
        print(json.dumps({"status": value["status"],
                          "hit_count": value["hit_count"],
                          "attempt_id": value["attempt_id"]}))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
