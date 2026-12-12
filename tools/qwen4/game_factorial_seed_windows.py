"""Read-only pinned Research4 tracked-source seed scan for the R5 2-by-2 Game.

Windows writes only a small immutable Research5 private receipt. It reads R4
Git blobs at the pinned commit with optional locks disabled; it never checks
out, edits, or exports R4 private Game events. No model is imported or called.
"""
from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib

import yaml

import qualify


SCHEMA = "research5.qwen4-factorial-windows-r4-seed-scan.v1"
STATUS = "zero_prior_use_in_scanned_sources_and_indexes"
COMMIT = "32b664e9fa41442e290d0e9b0d0dd75260e618a1"
BRANCH_REF = "refs/heads/04-semantic-state-gated-lora"
SEEDS = (2026120701, 2026120702, 2026120703)
EXPECTED_ROOTS = ("results", "scenarios", "src", "config")
TEXT_SUFFIXES = frozenset({
    ".json", ".jsonl", ".yaml", ".yml", ".py", ".md", ".txt",
    ".csv", ".tsv", ".toml", ".js", ".mjs", ".html", ".css",
    ".xml", ".ini", ".cfg", ".rst", ".ipynb", ".sql",
})
MAX_TEXT_BYTES = 16 * 1024 * 1024
ATTEMPT_ID = re.compile(r"attempt_[0-9]{4}\Z")
SEED_FIELDS = frozenset({
    "seed", "seeds", "world_seed", "hidden_simulator_seed",
    "generation_seed", "simulator_seed", "evaluation_seed", "case_seed",
    "seed_id", "incident_seed", "scenario_seed",
})
CASE_FIELDS = frozenset({
    "case_id", "case_ids", "scenario_id", "scenario", "episode_id",
    "episode_ids", "run_id", "binding_path", "lease_path",
})
HEX40 = re.compile(r"[0-9a-f]{40}\Z")
HEX64 = re.compile(r"[0-9a-f]{64}\Z")


class FreshnessError(ValueError):
    """A pinned source, scan, or zero-hit gate did not pass."""


def require(ok: bool, message: str) -> None:
    if not ok:
        raise FreshnessError(message)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def text_allowed(path: str) -> bool:
    """Bound the source scan to tracked, human-readable study formats."""
    return Path(path).suffix.lower() in TEXT_SUFFIXES


def _seed_pattern(seeds: tuple[int, ...]) -> re.Pattern:
    require(seeds and len(set(seeds)) == len(seeds)
            and all(type(value) is int and 0 <= value < 2**31 for value in seeds),
            "Invalid finite seed cohort")
    return re.compile(r"(?<!\d)(?:" + "|".join(map(str, seeds)) + r")(?!\d)")


def detect_hits(path: str, raw: bytes,
                seeds: tuple[int, ...] = SEEDS) -> list[dict]:
    """Return only seed/key/path-kind metadata; never return source content."""
    pattern = _seed_pattern(seeds)
    require(text_allowed(path), "Seed detector needs an allowlisted text path")
    require(len(raw) <= MAX_TEXT_BYTES, "Text source exceeds bounded seed scan size")
    try:
        value = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise FreshnessError("Tracked text source is not UTF-8") from exc
    found: set[tuple[int, str, str]] = set()

    def add(text: str, kind: str, field: str) -> None:
        for match in pattern.finditer(text):
            found.add((int(match.group()), kind, field))

    add(Path(path).name, "filename", "basename")
    for component in Path(path).parts[:-1]:
        add(component, "path_component", "relative_directory")

    def walk(item, field: str = "$") -> None:
        if isinstance(item, dict):
            for key, child in item.items():
                name = str(key).lower()
                next_field = field + "." + str(key)
                if pattern.fullmatch(str(key)):
                    add(str(key), "structured_key", next_field)
                if name in SEED_FIELDS:
                    if type(child) is int or isinstance(child, str):
                        add(str(child), "seed_field", next_field)
                    elif isinstance(child, list):
                        for index, entry in enumerate(child):
                            if type(entry) is int or isinstance(entry, str):
                                add(str(entry), "seed_field", next_field + f"[{index}]")
                if name in CASE_FIELDS or name.endswith(("_case_id", "_seed", "_path")):
                    if isinstance(child, str):
                        add(child, "case_or_path_field", next_field)
                    elif isinstance(child, list):
                        for index, entry in enumerate(child):
                            if isinstance(entry, str):
                                add(entry, "case_or_path_field", next_field + f"[{index}]")
                if name in {"source", "text"} and Path(path).suffix.lower() == ".ipynb":
                    lines = child if isinstance(child, list) else [child]
                    for index, line in enumerate(lines):
                        if (isinstance(line, str) and re.search(
                            r"(?i)\b(?:seed|case[_ -]?id|episode[_ -]?id)\b", line)):
                            add(line, "notebook_source_field", next_field + f"[{index}]")
                walk(child, next_field)
        elif isinstance(item, list):
            for index, child in enumerate(item):
                walk(child, field + f"[{index}]")

    suffix = Path(path).suffix.lower()
    try:
        if suffix in {".json", ".ipynb"}:
            walk(json.loads(value))
        elif suffix == ".jsonl":
            for index, line in enumerate(value.splitlines(), 1):
                if line.strip():
                    walk(json.loads(line), f"$line[{index}]")
        elif suffix in {".yaml", ".yml"}:
            for index, document in enumerate(yaml.safe_load_all(value), 1):
                walk(document, f"$document[{index}]")
        elif suffix == ".toml":
            walk(tomllib.loads(value))
        elif suffix in {".csv", ".tsv"}:
            reader = csv.DictReader(io.StringIO(value),
                                    delimiter="," if suffix == ".csv" else "\t")
            for index, row in enumerate(reader, 2):
                walk(row, f"$row[{index}]")
        elif suffix == ".py":
            tree = ast.parse(value, filename=path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant):
                    if type(node.value) is int and node.value in seeds:
                        add(str(node.value), "python_integer_literal", f"line:{node.lineno}")
                    elif isinstance(node.value, str):
                        add(node.value, "python_string_literal", f"line:{node.lineno}")
        else:
            for index, line in enumerate(value.splitlines(), 1):
                if re.search(r"(?i)\b(?:seed|case[_ -]?id|episode[_ -]?id|run[_ -]?id)\b", line):
                    add(line, "study_text_field", f"line:{index}")
    except (ValueError, SyntaxError, csv.Error, yaml.YAMLError) as exc:
        raise FreshnessError("Tracked structured text could not be parsed") from exc
    return [{"seed": seed, "kind": kind, "field": field}
            for seed, kind, field in sorted(found)]


def git_read(repo: Path, *args: str) -> bytes:
    environment = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    result = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), *args],
                            env=environment, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, check=False)
    if result.returncode != 0:
        raise FreshnessError(f"Read-only Git source query failed: {args[0]}")
    return result.stdout


def scan_pinned_r4(repo: Path, *, commit: str = COMMIT,
                   branch_ref: str = BRANCH_REF,
                   seeds: tuple[int, ...] = SEEDS) -> dict:
    """Read pinned Git blobs, not the mutable R4 worktree or private .local."""
    _seed_pattern(seeds)
    root = repo.resolve(strict=True)
    declared = Path(git_read(root, "rev-parse", "--show-toplevel").decode().strip()).resolve()
    require(declared == root and HEX40.fullmatch(commit) is not None,
            "Expected exact Research4 repository root and commit")
    require(git_read(root, "cat-file", "-t", commit).strip() == b"commit",
            "Pinned Research4 source object is not a commit")
    remote = git_read(root, "ls-remote", "--exit-code", "origin", branch_ref).decode().strip()
    require(remote == f"{commit}\t{branch_ref}",
            "Pinned Research4 remote branch tip differs")
    entries = git_read(root, "ls-tree", "-r", "-z", commit).split(b"\x00")
    inventories = {name: {} for name in EXPECTED_ROOTS}
    inventories["other_tracked_text"] = {}
    skipped_binary = skipped_oversize = 0
    hits: list[dict] = []
    for record in entries:
        if not record:
            continue
        try:
            descriptor, raw_name = record.split(b"\t", 1)
            mode, kind, blob_sha = descriptor.decode("ascii").split(" ")
            name = raw_name.decode("utf-8")
        except (ValueError, UnicodeDecodeError) as exc:
            raise FreshnessError("Pinned Research4 Git tree record differs") from exc
        if kind != "blob":
            raise FreshnessError("Pinned Research4 tree has a non-blob study entry")
        if not text_allowed(name):
            skipped_binary += 1
            continue
        require(mode in {"100644", "100755"} and HEX40.fullmatch(blob_sha) is not None,
                "Pinned Research4 text source is a symlink or invalid blob")
        size = int(git_read(root, "cat-file", "-s", blob_sha).strip())
        require(size <= MAX_TEXT_BYTES,
                "Pinned Research4 allowlisted text source exceeds 16 MiB scan limit")
        data = git_read(root, "cat-file", "blob", blob_sha)
        require(len(data) == size, "Pinned Research4 blob size changed while reading")
        label = name.split("/", 1)[0]
        label = label if label in inventories else "other_tracked_text"
        inventories[label][name] = sha(data)
        for hit in detect_hits(name, data, seeds):
            hits.append({"source": "Research4_tracked", "path": name, **hit})
    require(all(inventories[name] for name in EXPECTED_ROOTS),
            "Pinned Research4 expected tracked study root is missing/unreadable")
    roots = [{"label": label, "file_count": len(files),
              "inventory_sha256": sha(canonical(files)),
              "files_sha256": dict(sorted(files.items()))}
             for label, files in sorted(inventories.items())]
    return {"schema": SCHEMA,
            "status": STATUS if not hits else "prior_seed_hit_detected",
            "target_seeds": list(seeds), "source_commit": commit,
            "source_branch_ref": branch_ref,
            "tracked_roots": roots,
            "scanned_text_files": sum(len(files) for files in inventories.values()),
            "skipped_binary_files": skipped_binary,
            "skipped_oversize_files": skipped_oversize,
            "hit_count": len(hits), "hits": hits,
            "scan_policy_sha256": sha(Path(__file__).read_bytes()),
            "created_utc": datetime.now(timezone.utc).isoformat()}


def verify_windows_receipt(path: Path, *,
                           private_root: Path | None = None) -> dict:
    private_root = private_root or qualify.STUDY_LOCAL
    require(not path.is_symlink(), "Windows R4 seed witness cannot be a symlink")
    target = path.resolve(strict=True)
    expected_root = private_root.resolve(strict=True) / "game/seed_freshness/windows_r4"
    require(target.is_file() and target.name == "RECEIPT.json"
            and target.parent.parent == expected_root
            and ATTEMPT_ID.fullmatch(target.parent.name) is not None
            and int(target.parent.name[-4:]) >= 1,
            "Windows R4 seed witness must be private R5 evidence")
    try:
        value = json.loads(target.read_bytes())
        datetime_value = datetime.fromisoformat(str(value.get("created_utc", "")))
    except (ValueError, UnicodeError, TypeError) as exc:
        raise FreshnessError("Windows R4 seed witness is not valid JSON/UTC") from exc
    roots = value.get("tracked_roots")
    labels = ({row.get("label") for row in roots}
              if isinstance(roots, list) and all(isinstance(row, dict) for row in roots)
              else set())
    require(value.get("schema") == SCHEMA and value.get("status") == STATUS
            and value.get("target_seeds") == list(SEEDS)
            and value.get("source_commit") == COMMIT
            and value.get("source_branch_ref") == BRANCH_REF
            and labels == set(EXPECTED_ROOTS) | {"other_tracked_text"}
            and isinstance(roots, list) and len(roots) == 5
            and all(isinstance(row, dict)
                    and type(row.get("file_count")) is int
                    and row["file_count"] >= (1 if row["label"] in EXPECTED_ROOTS else 0)
                    and isinstance(row.get("files_sha256"), dict)
                    and row["file_count"] == len(row["files_sha256"])
                    and all(isinstance(name, str) and name
                            and not Path(name).is_absolute()
                            and ":" not in name and "\\" not in name
                            and ".." not in Path(name).parts
                            and (name.split("/", 1)[0] == row["label"]
                                 if row["label"] in EXPECTED_ROOTS
                                 else name.split("/", 1)[0] not in EXPECTED_ROOTS)
                            and isinstance(digest, str)
                            and HEX64.fullmatch(digest) is not None
                            for name, digest in row["files_sha256"].items())
                    and isinstance(row.get("inventory_sha256"), str)
                    and HEX64.fullmatch(row["inventory_sha256"]) is not None
                    and row["inventory_sha256"] == sha(canonical(row["files_sha256"]))
                    for row in roots)
            and value.get("scanned_text_files") == sum(
                row["file_count"] for row in roots)
            and type(value.get("skipped_binary_files")) is int
            and value["skipped_binary_files"] >= 0
            and type(value.get("skipped_oversize_files")) is int
            and value["skipped_oversize_files"] == 0
            and value.get("hit_count") == 0 and value.get("hits") == []
            and value.get("scan_policy_sha256") == sha(Path(__file__).read_bytes())
            and datetime_value.tzinfo is not None,
            "Windows R4 seed witness identity, inventory or zero-hit proof differs")
    return value


def write_windows_receipt(repo: Path, output: Path) -> dict:
    result = scan_pinned_r4(repo)
    require(result["status"] == STATUS and result["hit_count"] == 0,
            "Pinned Research4 source already used a proposed factorial seed")
    private = qualify.STUDY_LOCAL.resolve(strict=True)
    target = output.resolve(strict=False)
    witness_root = private / "game/seed_freshness/windows_r4"
    require(target.name == "RECEIPT.json"
            and ATTEMPT_ID.fullmatch(target.parent.name) is not None
            and int(target.parent.name[-4:]) >= 1
            and target.parent.parent == witness_root
            and not target.exists() and not target.is_symlink(),
            "Windows R4 seed witness output must be a new R5 private attempt")
    target.parent.mkdir(parents=True, exist_ok=False)
    with target.open("xb") as stream:
        stream.write(canonical(result) + b"\n")
    verify_windows_receipt(target)
    return {"status": STATUS, "receipt_sha256": sha(target.read_bytes()),
            "scanned_text_files": result["scanned_text_files"],
            "output": str(target)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--r4-repo", type=Path,
                        default=qualify.ROOT.parent / "Research4")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        if not args.execute:
            print(json.dumps({"schema": SCHEMA, "status": "plan_only_no_write",
                              "source_commit": COMMIT,
                              "target_seeds": list(SEEDS),
                              "tracked_root_labels": list(EXPECTED_ROOTS) +
                                  ["other_tracked_text"]}))
            return 0
        require(sys.platform == "win32" and args.output is not None,
                "Windows R4 witness execution requires Windows and private output")
        print(json.dumps(write_windows_receipt(args.r4_repo, args.output)))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
