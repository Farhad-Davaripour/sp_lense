"""Bind future local training to the 64 GiB Mac Mini and one shared model lease.

This module is a new runtime revision. It does not qualify a past Studio run
or authorize a model call by itself. A local cutover receipt, a single-use
plan, and a model-free preflight are required before a new training run.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import sysconfig

import psutil

from src.research_paths import fine_tune_root, training_state_root


PROJECT = fine_tune_root()
LOCAL = training_state_root()
RUNTIME = "research4.mini64-training.v1"
VENV = LOCAL / "envs/mini-training"
INTERPRETER = VENV / "bin/python"
PYTHON_BASE = LOCAL / "python"
PACKAGES = {
    "mlx": "0.32.4",
    "mlx-metal": "0.32.4",
    "mlx-lm": "0.32.2",
    "transformers": "5.22.2",
    "safetensors": "0.8.0",
    "psutil": "7.2.2",
}
LEASE = PROJECT / ".local/validation/qwen38_shared_v1/inference.lock"
LEGACY_LEASE = Path.home() / "repos/sp_lense4/research4/.local/validation/qwen38_shared_v1/inference.lock"
MODEL = LOCAL / "models/qwen3.8-27b-mlx-4bit"
MANIFEST = LOCAL / "models/qwen3.8-27b-mlx-4bit.manifest.json"
MODEL_MANIFEST_SHA256 = "e126c678d420b65a2c5157c0bca0a3fb162cad6b96e4a067912418e0959d7461"
CUTOVER = LOCAL / "mini_runtime/CUTOVER_RECEIPT.json"
EXPECTED_MEMORY_BYTES = 64 * 1024**3
MODEL_PROCESSES = (
    "mini_case_endpoint.py",
    "new_seed_case_endpoint.py",
    "game_training_launcher.py",
    "game_training_worker.py",
    "run_rank16_free_running.py",
    "serve_rank16_infrastructure.py",
    "serve_qwen_base_infrastructure.py",
    "mlx_lm.server",
)


def _chip_name() -> str:
    """Read the actual Apple chip, not an inference from available memory."""
    data = subprocess.check_output(
        ["/usr/sbin/system_profiler", "SPHardwareDataType", "-json"],
        timeout=15,
    )
    rows = json.loads(data)["SPHardwareDataType"]
    if len(rows) != 1 or not isinstance(rows[0].get("chip_type"), str):
        raise RuntimeError("Cannot establish the Mini chip identity")
    return rows[0]["chip_type"]


def _canonical(path: Path, label: str) -> None:
    if path.is_symlink() or path.resolve() != path:
        raise RuntimeError(f"{label} must be a canonical nonsymlink path")


def verify_cutover_receipt() -> dict:
    """Require a separately reviewed local handoff from the retired runtime."""
    if CUTOVER.is_symlink() or not CUTOVER.is_file():
        raise RuntimeError("Mini cutover receipt is missing")
    value = json.loads(CUTOVER.read_text(encoding="utf-8"))
    expected = {
        "schema": "research4.mini64-training-cutover.v1",
        "status": "qualified_model_free",
        "project": str(PROJECT),
        "state_root": str(LOCAL),
        "shared_lease": str(LEASE),
        "legacy_launch_admission_disabled": True,
        "host_chip": "Apple M5 Pro",
        "physical_memory_bytes": EXPECTED_MEMORY_BYTES,
        "model_manifest_sha256": MODEL_MANIFEST_SHA256,
    }
    if value != expected:
        raise RuntimeError("Mini cutover receipt differs from the reviewed binding")
    return value


def require_mini() -> None:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError("This workload requires the Apple-silicon Mac Mini")
    expected_project = Path.home() / "repos/Research4"
    if PROJECT != expected_project or any("onedrive" in p.casefold() for p in PROJECT.parts):
        raise RuntimeError("The active project must be the canonical Mini checkout")
    if LOCAL != PROJECT / ".local/training":
        raise RuntimeError("The private training state root differs")
    for path, label in ((PROJECT, "Project"), (LOCAL, "Training state"),
                        (MODEL, "Base model"), (MANIFEST, "Model manifest")):
        _canonical(path, label)
    if _chip_name() != "Apple M5 Pro" or psutil.virtual_memory().total != EXPECTED_MEMORY_BYTES:
        raise RuntimeError("Mini chip or physical memory differs")
    if Path(sys.executable).absolute() != INTERPRETER:
        raise RuntimeError("Pinned Mini training interpreter differs")
    site = Path(sysconfig.get_path("purelib")).resolve()
    if (
        Path(sys.prefix).resolve() != VENV
        or not site.is_relative_to(VENV)
        or not Path(sys.base_prefix).resolve().is_relative_to(PYTHON_BASE)
        or not INTERPRETER.resolve().is_relative_to(PYTHON_BASE)
    ):
        raise RuntimeError("Python and package directories must remain inside Mini training state")
    for name, version in PACKAGES.items():
        package = importlib.metadata.distribution(name)
        if package.version != version or Path(package.locate_file("")).resolve() != site:
            raise RuntimeError("Pinned Mini training dependency differs: " + name)
    if not LEASE.parent.is_dir() or LEASE.parent.resolve() != LEASE.parent:
        raise RuntimeError("Canonical shared Game/training lease parent is unavailable")
    if not MODEL.is_dir() or not MANIFEST.is_file():
        raise RuntimeError("Canonical Mini model files are unavailable")
    import hashlib
    if hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != MODEL_MANIFEST_SHA256:
        raise RuntimeError("Mini model manifest bytes differ")
    verify_cutover_receipt()


def require_idle(min_available: int, process_ids=()) -> None:
    # acquire() checks the shared lease atomically. This check also runs after
    # our own acquisition, so only the retired runtime's lease is inspected.
    if LEGACY_LEASE.exists():
        raise RuntimeError("The legacy model lease is held")
    if (PROJECT / ".local/monitor/local_game_service/service.lock").exists():
        raise RuntimeError("A resident Game service lease is held")
    if psutil.virtual_memory().available < min_available:
        raise RuntimeError("Insufficient available memory for Mini training")
    excluded = {os.getpid(), *process_ids}
    for process in psutil.process_iter(["pid", "uids", "cmdline"]):
        info = process.info
        if info["pid"] in excluded:
            continue
        if info["uids"] is None:
            raise RuntimeError("Cannot inspect a Mini process UID")
        if info["uids"].real != os.getuid():
            continue
        if info["cmdline"] is None:
            raise RuntimeError("Cannot inspect a same-user Mini process")
        if any(Path(arg).name in MODEL_PROCESSES for arg in info["cmdline"]):
            raise RuntimeError("A known Research4 model process is active")


def use_canonical_model(local_api) -> None:
    local_api.MODEL = MODEL
    local_api.MANIFEST = MANIFEST


def acquire(lock: Path, owner: dict) -> None:
    """Publish an exclusive claim. An uncertain claim remains held."""
    if lock != LEASE or not lock.parent.is_dir() or lock.parent.resolve() != lock.parent:
        raise RuntimeError("Shared lease parent is missing or noncanonical")
    if LEGACY_LEASE.exists():
        raise RuntimeError("Legacy model lease is held")
    lock.mkdir(mode=0o700, exist_ok=False)
    with (lock / "owner.json").open("x", encoding="utf-8") as output:
        json.dump(owner, output, indent=2, allow_nan=False)
        output.flush()
        os.fsync(output.fileno())


def release(lock: Path, owner: dict) -> None:
    """Release only our exact claim after confirmed owned-process cleanup."""
    owner_path = lock / "owner.json"
    if (
        lock != LEASE
        or lock.is_symlink()
        or owner_path.is_symlink()
        or set(lock.iterdir()) != {owner_path}
        or json.loads(owner_path.read_text(encoding="utf-8")) != owner
    ):
        raise RuntimeError("Mini lease contents changed; retain it for review")
    owner_path.unlink()
    lock.rmdir()
