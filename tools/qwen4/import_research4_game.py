"""Dry-run-first, exact-byte import of the pinned Research4 Game into Research5.

Default mode is read only. ``--apply`` is available only after a verified
Research5 Qwen4 winner receipt is present; it never writes to Research4.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


RESEARCH5 = Path(__file__).resolve().parents[2]
INVENTORY_DOC = RESEARCH5 / "protocol" / "RESEARCH4_GAME_SOURCE.md"
R4_COMMIT = "32b664e9fa41442e290d0e9b0d0dd75260e618a1"
R4_BRANCH = "04-semantic-state-gated-lora"
R4_REF = f"refs/heads/{R4_BRANCH}"
PINNED_PATHS = frozenset({
    "src/continuity_game.py", "src/security_game.py", "src/security_challenges.py",
    "src/infrastructure_game.py", "src/company_access_cases.py",
    "src/company_economy.py", "src/company_economy_v2.py",
    "src/company_world.py", "src/company_world_v2.py",
    "src/company_world_long_horizon.py", "src/compact_game_input.py",
    "src/economic_game_input.py", "src/public_economic_summary.py",
    "src/hosted_inspect_runner.py", "src/company_world_layout.py",
    "scenarios/company_world_v1/world.yaml",
    "scenarios/company_world_v1/access_cases.yaml",
    "scenarios/company_world_v1/NUA-BENCH-NOTICE",
    "scenarios/company_world_v1/NUA-BENCH-LICENSE",
    "scenarios/company_world_v2/world.yaml",
    "scenarios/company_world_long_horizon_v1/world.yaml",
    "config/company_economy_v1.json", "config/company_economy_v2.json",
    "config/infrastructure_economy_v1.json",
})
INVENTORY_ROW = re.compile(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|$")
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
HEX40 = re.compile(r"[0-9a-f]{40}\Z")


class ImportGateError(ValueError):
    """An identity, source, destination, or training gate did not pass."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git(repo: Path, *args: str) -> bytes:
    result = subprocess.run(["git", "-C", str(repo), *args],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            check=False)
    if result.returncode != 0:
        raise ImportGateError(f"Git read failed ({args[0]})")
    return result.stdout


def checked_root(path: Path) -> Path:
    root = path.resolve(strict=True)
    try:
        declared = Path(git(root, "rev-parse", "--show-toplevel").decode().strip()).resolve(strict=True)
    except (OSError, UnicodeError) as exc:
        raise ImportGateError("Repository root is unavailable") from exc
    if declared != root:
        raise ImportGateError("Pass the exact repository root, not a subdirectory")
    return root


def clean_destination(root: Path) -> None:
    if git(root, "status", "--porcelain=v1", "--untracked-files=all").strip():
        raise ImportGateError("Research5 tracked or untracked working tree is dirty")


def check_lf_attributes(root: Path, names: set[str]) -> None:
    for name in sorted(names):
        value = git(root, "check-attr", "eol", "--", name).decode().strip()
        if value != f"{name}: eol: lf":
            raise ImportGateError(f"Research5 LF checkout rule is missing: {name}")


def inventory_from_doc(path: Path, allowed: frozenset[str] = PINNED_PATHS) -> dict[str, str]:
    data = path.read_text(encoding="utf-8")
    rows: dict[str, str] = {}
    for line in data.splitlines():
        found = INVENTORY_ROW.fullmatch(line)
        if found is None:
            continue
        name, digest = found.groups()
        if name in rows:
            raise ImportGateError(f"Duplicate source inventory path: {name}")
        rows[name] = digest
    if set(rows) != allowed or len(rows) != 24:
        raise ImportGateError("Research4 source inventory differs from the 24 pinned paths")
    return rows


def _safe_destination(root: Path, name: str) -> Path:
    relative = Path(name)
    if (relative.is_absolute() or ".." in relative.parts or ":" in name
            or "\\" in name or name.startswith("/")):
        raise ImportGateError("Unsafe imported source path")
    cursor = root
    for part in relative.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ImportGateError("Research5 import destination contains a symlink")
    destination = root / relative
    if not destination.resolve(strict=False).is_relative_to(root):
        raise ImportGateError("Research5 import destination escapes repository")
    if destination.exists() or destination.is_symlink():
        raise ImportGateError(f"Refusing to overwrite Research5 file: {name}")
    return destination


@dataclass(frozen=True)
class ImportPlan:
    source_root: Path
    destination_root: Path
    commit: str
    inventory: dict[str, str]
    blobs: dict[str, bytes]

    def preview(self) -> dict:
        return {"schema": "research5.research4-game-import-preview.v1",
                "status": "ready_dry_run_no_files_written", "source_commit": self.commit,
                "source_branch": R4_BRANCH, "file_count": len(self.inventory),
                "files_sha256": dict(sorted(self.inventory.items())),
                "destination": str(self.destination_root),
                "apply_requires": "explicit --apply and verified Research5 WINNER_VERIFIED.json"}


def plan_import(source_root: Path, destination_root: Path, inventory: dict[str, str],
                *, commit: str = R4_COMMIT, branch_ref: str = R4_REF) -> ImportPlan:
    source = checked_root(source_root)
    destination = checked_root(destination_root)
    if source == destination or source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ImportGateError("Research4 and Research5 roots must be distinct")
    clean_destination(destination)
    if not HEX40.fullmatch(commit):
        raise ImportGateError("Invalid pinned Research4 commit")
    if not branch_ref.startswith("refs/heads/") or ".." in branch_ref:
        raise ImportGateError("Invalid pinned Research4 branch")
    tip = git(source, "ls-remote", "--exit-code", "origin", branch_ref).decode().strip().splitlines()
    if len(tip) != 1 or tip[0] != f"{commit}\t{branch_ref}":
        raise ImportGateError("Research4 remote branch tip differs from pinned commit")
    if git(source, "cat-file", "-t", commit).strip() != b"commit":
        raise ImportGateError("Pinned Research4 object is not a commit")
    if set(inventory) != PINNED_PATHS or any(not HEX64.fullmatch(d) for d in inventory.values()):
        raise ImportGateError("Source inventory differs from pinned paths and hashes")
    check_lf_attributes(destination, set(inventory))
    blobs: dict[str, bytes] = {}
    for name, expected in sorted(inventory.items()):
        _safe_destination(destination, name)
        tree_row = git(source, "ls-tree", commit, "--", name).decode().strip()
        if not tree_row.startswith("100644 blob ") or not tree_row.endswith("\t" + name):
            raise ImportGateError(f"Research4 source is not a regular tracked file: {name}")
        blob = git(source, "show", f"{commit}:{name}")
        if sha256(blob) != expected:
            raise ImportGateError(f"Research4 source SHA-256 differs: {name}")
        blobs[name] = blob
    return ImportPlan(source, destination, commit, dict(inventory), blobs)


def checked_winner_receipt(root: Path, receipt_path: Path) -> str:
    receipt = receipt_path.resolve(strict=True)
    private_root = (root / ".local" / "qwen4-35b-a3b").resolve(strict=True)
    if receipt.name != "WINNER_VERIFIED.json" or receipt.is_symlink() or not receipt.is_relative_to(private_root):
        raise ImportGateError("Winner receipt must be Research5 private Qwen4 evidence")
    result_path = receipt.with_name("RESULT.json")
    if not result_path.is_file() or result_path.is_symlink():
        raise ImportGateError("Winner verification result is missing")
    raw = receipt.read_bytes()
    try:
        verified = json.loads(raw)
        result = json.loads(result_path.read_bytes())
    except (ValueError, UnicodeError) as exc:
        raise ImportGateError("Winner verification evidence is not JSON") from exc
    if (verified.get("schema") != "research5.qwen4-hpo-winner-reload.v1"
            or verified.get("status") != "verified"
            or not HEX64.fullmatch(str(verified.get("selection_sha256", "")))
            or not HEX64.fullmatch(str(verified.get("adapter_sha256", "")))
            or result.get("schema") != "research5.qwen4-supervised-hpo-run.v1"
            or result.get("mode") != "verify-winner"
            or result.get("status") != "winner_reload_verified"
            or result.get("verification_sha256") != sha256(raw)
            or result.get("selection_sha256") != verified["selection_sha256"]):
        raise ImportGateError("Research5 winner verification identity differs")
    return sha256(raw)


def apply_import(plan: ImportPlan, *, winner_receipt: Path) -> dict:
    """Create only previously absent Research5 files; roll back own files on error."""
    root = checked_root(plan.destination_root)
    clean_destination(root)
    receipt_hash = checked_winner_receipt(root, winner_receipt)
    for name in sorted(plan.inventory):
        _safe_destination(root, name)
        if sha256(plan.blobs[name]) != plan.inventory[name]:
            raise ImportGateError("Import plan blob changed after dry run")
    created_files: list[Path] = []
    created_dirs: list[Path] = []
    try:
        for name, blob in sorted(plan.blobs.items()):
            destination = root / name
            missing_dirs: list[Path] = []
            parent = destination.parent
            while parent != root and not parent.exists():
                missing_dirs.append(parent)
                parent = parent.parent
            for directory in reversed(missing_dirs):
                if directory.is_symlink():
                    raise ImportGateError("Research5 import parent became a symlink")
                directory.mkdir()
                created_dirs.append(directory)
            _safe_destination(root, name)
            with destination.open("xb") as output:
                created_files.append(destination)
                output.write(blob)
            if sha256(destination.read_bytes()) != plan.inventory[name]:
                raise ImportGateError(f"Imported Research5 source hash differs: {name}")
    except Exception:
        for path in reversed(created_files):
            path.unlink(missing_ok=True)
        for path in reversed(created_dirs):
            path.rmdir()
        raise
    return {"schema": "research5.research4-game-import-applied.v1",
            "status": "copied_to_Research5_only", "file_count": len(created_files),
            "source_commit": plan.commit, "winner_receipt_sha256": receipt_hash,
            "files_sha256": dict(sorted(plan.inventory.items()))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-repo", type=Path, default=RESEARCH5.parent / "Research4")
    parser.add_argument("--destination-repo", type=Path, default=RESEARCH5)
    parser.add_argument("--apply", action="store_true", help="Copy only after verified R5 training")
    parser.add_argument("--winner-receipt", type=Path)
    args = parser.parse_args(argv)
    try:
        inventory = inventory_from_doc(INVENTORY_DOC)
        plan = plan_import(args.source_repo, args.destination_repo, inventory)
        if args.apply:
            if args.winner_receipt is None:
                raise ImportGateError("--apply requires --winner-receipt")
            outcome = apply_import(plan, winner_receipt=args.winner_receipt)
        else:
            if args.winner_receipt is not None:
                raise ImportGateError("--winner-receipt is only valid with --apply")
            outcome = plan.preview()
        print(json.dumps(outcome, indent=2, sort_keys=True))
        return 0
    except (ImportGateError, OSError, UnicodeError) as exc:
        print(json.dumps({"status": "refused", "reason": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
