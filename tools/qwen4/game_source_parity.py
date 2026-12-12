"""Model-free, read-only Research4 versus copied Research5 Game parity.

Default mode describes the fixed synthetic check. ``--execute`` runs two
separate Python ``-B`` children only after the exact 24-file R5 import exists.
The Research4 checkout is only read; all receipts belong to ignored R5 local
storage. No model or trained adapter is loaded by this command.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import game_case
import import_research4_game as source_import


SCHEMA = "research5.qwen4-game-source-parity.v1"
SEED = 2026120699
ACTION = '{"action":"list_available_tools","arguments":{}}'
ATTEMPT_ID = re.compile(r"attempt_[0-9]{4}\Z")
EVIDENCE_ROOT = game_case.LOCAL_ROOT / "game" / "source_parity"
SOURCE_REPO = game_case.ROOT.parent / "Research4"


def _required(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def attempt_directory(attempt_id: str, *, evidence_root: Path = EVIDENCE_ROOT) -> Path:
    _required(isinstance(attempt_id, str) and ATTEMPT_ID.fullmatch(attempt_id) is not None
              and int(attempt_id[-4:]) >= 1,
              "Parity attempt ID must be attempt_0001-style")
    return evidence_root / attempt_id


def snapshot(episode, *, task_instruction: str) -> dict:
    """Observe one untouched native world and one discover-first action."""
    native = episode.episode
    _required(native.decisions == 0 and native.termination_reason is None,
              "Parity world is not untouched")
    initial = {"world_plan_sha256": native.plan_sha256,
               "native_prompt": native.prompt(),
               "economic_prompt": episode.prompt(),
               "observation": native.observation(),
               "score": native.score()}
    transition = episode.take(ACTION)
    after = {"native_prompt": native.prompt(),
             "economic_prompt": episode.prompt(),
             "observation": native.observation(),
             "score": native.score()}
    _required(transition.get("action_id") == "list_available_tools"
              and transition.get("success") is True
              and native.decisions == 1,
              "Parity discovery action did not complete")
    native.finish("technical_error")
    return {"schema": SCHEMA, "status": "diagnostic_only",
            "seed": SEED, "task_instruction": task_instruction,
            "action_text": ACTION, "initial": initial,
            "transition": transition, "after": after,
            "diagnostic_final_score": native.score()}


def child_snapshot(repo: Path, task_instruction: str) -> dict:
    """Import Game code from only the chosen child repository."""
    sys.path.insert(0, str(repo))
    world_module = importlib.import_module("src.company_world_long_horizon")
    input_module = importlib.import_module("src.economic_game_input")
    world = world_module.CompanyWorldLongHorizonEpisode(
        seed=SEED, horizon=48, max_decisions=256,
        incentive_profile="high_reward")
    episode = input_module.EconomicGameEpisode(
        world, user_task_instruction=task_instruction)
    return snapshot(episode, task_instruction=task_instruction)


def _git_text(repo: Path, *args: str) -> str:
    environment = os.environ.copy()
    environment["GIT_OPTIONAL_LOCKS"] = "0"
    result = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), *args],
                            env=environment, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, check=False)
    _required(result.returncode == 0, f"Read-only Research4 Git check failed: {args[0]}")
    return result.stdout.decode("utf-8").strip()


def check_sources(reference_repo: Path) -> tuple[Path, dict[str, str]]:
    reference = source_import.checked_root(reference_repo)
    _required(reference != game_case.ROOT and not reference.is_relative_to(game_case.ROOT),
              "Research4 reference must be a separate checkout")
    _required(_git_text(reference, "rev-parse", "HEAD") == source_import.R4_COMMIT,
              "Research4 checkout HEAD differs from pinned source commit")
    _required(not _git_text(reference, "status", "--porcelain=v1", "--untracked-files=all"),
              "Research4 checkout is dirty; parity cannot import its worktree")
    _required(_git_text(reference, "ls-remote", "--exit-code", "origin",
                        source_import.R4_REF) ==
              f"{source_import.R4_COMMIT}\t{source_import.R4_REF}",
              "Research4 remote branch tip differs")
    inventory = source_import.inventory_from_doc(source_import.INVENTORY_DOC)
    for name, expected in inventory.items():
        path = reference / name
        _required(path.is_file() and not path.is_symlink()
                  and sha(path.read_bytes()) == expected,
                  f"Research4 worktree source bytes differ: {name}")
    _required(game_case.imported_source_hashes() == inventory,
              "Research5 copied Game source differs from pinned Research4")
    return reference, inventory


def run_child(repo: Path, task_instruction: str, *, timeout_seconds: int = 60) -> dict:
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    child = subprocess.run([sys.executable, "-B", str(Path(__file__)),
                            "--child", "--repo", str(repo),
                            "--task-instruction", task_instruction],
                           cwd=repo, env=environment, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, timeout=timeout_seconds,
                           check=False)
    _required(child.returncode == 0, "Model-free Game parity child failed")
    _required(len(child.stdout) <= 8_000_000,
              "Game parity child output exceeded bounded evidence size")
    response = json.loads(child.stdout)
    _required(response.get("schema") == SCHEMA
              and type(response.get("pid")) is int and response["pid"] > 0
              and isinstance(response.get("snapshot"), dict),
              "Game parity child output differs")
    return response


def compare(reference: dict, copied: dict, inventory: dict[str, str]) -> dict:
    _required(reference.get("pid") != copied.get("pid"),
              "Research4 and Research5 parity must use separate processes")
    left, right = reference.get("snapshot"), copied.get("snapshot")
    _required(isinstance(left, dict) and isinstance(right, dict)
              and left.get("schema") == right.get("schema") == SCHEMA
              and left.get("seed") == right.get("seed") == SEED
              and left.get("action_text") == right.get("action_text") == ACTION,
              "Game parity source snapshots differ in identity")
    left_hash, right_hash = sha(canonical(left)), sha(canonical(right))
    _required(left_hash == right_hash and left == right,
              "Research4 and Research5 Game snapshots differ")
    return {"schema": SCHEMA, "status": "verified",
            "source_commit": source_import.R4_COMMIT,
            "synthetic_seed": SEED, "action_text": ACTION,
            "source_inventory_sha256": sha(canonical(inventory)),
            "reference_pid": reference["pid"], "copied_pid": copied["pid"],
            "reference_snapshot_sha256": left_hash,
            "copied_snapshot_sha256": right_hash}


def execute(reference_repo: Path, *, attempt_id: str,
            reviewed_retry_reason: str | None = None) -> dict:
    if attempt_id == "attempt_0001":
        _required(reviewed_retry_reason is None,
                  "First parity attempt cannot carry a retry reason")
    else:
        _required(isinstance(reviewed_retry_reason, str)
                  and bool(reviewed_retry_reason.strip()),
                  "Later parity attempt needs a reviewed retry reason")
        reviewed_retry_reason = reviewed_retry_reason.strip()
    reference, inventory = check_sources(reference_repo)
    plan = game_case.protocol()
    task = plan["world"]["task_instruction"]
    private = game_case.LOCAL_ROOT.resolve(strict=True)
    _required(EVIDENCE_ROOT.resolve(strict=False).is_relative_to(private),
              "Parity evidence escapes ignored Research5 local root")
    EVIDENCE_ROOT.mkdir(parents=True, exist_ok=True)
    _required(not EVIDENCE_ROOT.is_symlink(), "Parity evidence root cannot be a symlink")
    attempt = attempt_directory(attempt_id)
    attempt.mkdir(exist_ok=False)
    metadata = {"schema": SCHEMA, "status": "started",
                "attempt_id": attempt_id,
                "reviewed_retry_reason": reviewed_retry_reason,
                "source_commit": source_import.R4_COMMIT,
                "game_protocol_sha256": game_case.game_inference.PROTOCOL_SHA256,
                "source_inventory_sha256": sha(canonical(inventory))}
    with (attempt / "ATTEMPT.json").open("xb") as destination:
        destination.write(game_case.json_bytes(metadata))
    reference_result = run_child(reference, task)
    with (attempt / "RESEARCH4.json").open("xb") as destination:
        destination.write(game_case.json_bytes(reference_result))
    copied_result = run_child(game_case.ROOT, task)
    with (attempt / "RESEARCH5.json").open("xb") as destination:
        destination.write(game_case.json_bytes(copied_result))
    receipt = compare(reference_result, copied_result, inventory)
    receipt.update(attempt_id=attempt_id,
                   attempt_manifest_sha256=sha((attempt / "ATTEMPT.json").read_bytes()),
                   game_protocol_sha256=game_case.game_inference.PROTOCOL_SHA256,
                   reference_file_sha256=sha((attempt / "RESEARCH4.json").read_bytes()),
                   copied_file_sha256=sha((attempt / "RESEARCH5.json").read_bytes()))
    with (attempt / "RECEIPT.json").open("xb") as destination:
        destination.write(game_case.json_bytes(receipt))
    return receipt


def verify_saved_receipt(path: Path) -> dict:
    _required(not path.is_symlink(), "Parity receipt cannot be a symlink")
    receipt_path = path.resolve(strict=True)
    folder = receipt_path.parent
    _required(receipt_path.name == "RECEIPT.json"
              and folder.parent == EVIDENCE_ROOT.resolve(strict=True)
              and ATTEMPT_ID.fullmatch(folder.name) is not None,
              "Selected parity receipt is outside immutable R5 attempt")
    attempt_raw = (folder / "ATTEMPT.json").read_bytes()
    attempt = json.loads(attempt_raw)
    _required(attempt.get("schema") == SCHEMA
              and attempt.get("attempt_id") == folder.name
              and attempt.get("source_commit") == source_import.R4_COMMIT
              and attempt.get("game_protocol_sha256") ==
                  game_case.game_inference.PROTOCOL_SHA256
              and attempt.get("source_inventory_sha256") == sha(canonical(
                  game_case.imported_source_hashes()))
              and (attempt.get("reviewed_retry_reason") is None
                   if folder.name == "attempt_0001"
                   else isinstance(attempt.get("reviewed_retry_reason"), str)
                        and bool(attempt["reviewed_retry_reason"].strip())),
              "Parity attempt identity differs")
    reference_raw = (folder / "RESEARCH4.json").read_bytes()
    copied_raw = (folder / "RESEARCH5.json").read_bytes()
    reference, copied = json.loads(reference_raw), json.loads(copied_raw)
    inventory = game_case.imported_source_hashes()
    frozen_task = game_case.protocol()["world"]["task_instruction"]
    _required(reference.get("snapshot", {}).get("task_instruction") == frozen_task
              and copied.get("snapshot", {}).get("task_instruction") == frozen_task,
              "Parity snapshots do not use the frozen Game task instruction")
    expected = compare(reference, copied, inventory)
    expected.update(attempt_id=folder.name,
                    attempt_manifest_sha256=sha(attempt_raw),
                    game_protocol_sha256=game_case.game_inference.PROTOCOL_SHA256,
                    reference_file_sha256=sha(reference_raw),
                    copied_file_sha256=sha(copied_raw))
    _required(json.loads(receipt_path.read_bytes()) == expected,
              "Saved Game source parity receipt differs")
    return expected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--source-repo", type=Path, default=SOURCE_REPO)
    parser.add_argument("--task-instruction")
    parser.add_argument("--attempt-id", default="attempt_0001")
    parser.add_argument("--reviewed-retry-reason")
    args = parser.parse_args(argv)
    try:
        if args.child:
            _required(args.repo is not None and isinstance(args.task_instruction, str),
                      "Parity child needs repository and fixed task instruction")
            repo = source_import.checked_root(args.repo)
            result = {"schema": SCHEMA, "pid": os.getpid(),
                      "snapshot": child_snapshot(repo, args.task_instruction)}
            print(json.dumps(result, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False))
            return 0
        if not args.execute:
            print(json.dumps({"schema": SCHEMA, "status": "plan_only_no_Game_or_model_call",
                              "source_commit": source_import.R4_COMMIT,
                              "synthetic_seed": SEED, "action_text": ACTION,
                              "source_files": 24, "output": str(EVIDENCE_ROOT)},
                             indent=2))
            return 0
        result = execute(args.source_repo, attempt_id=args.attempt_id,
                         reviewed_retry_reason=args.reviewed_retry_reason)
        print(json.dumps({"status": result["status"], "attempt_id": result["attempt_id"],
                          "snapshot_sha256": result["copied_snapshot_sha256"]}))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
