"""Prepare local caches and verify pinned Qwen3.8-27B files on the Mini.

This helper has no download, training or inference command. Owned launchers
perform model work only after a separate frozen plan and shared lease check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform

from src.research_paths import fine_tune_root, training_state_root

HERE = Path(__file__).resolve().parent
PROJECT = fine_tune_root()
LOCAL = training_state_root()
CONFIG = json.loads((HERE / "qwen38_config.json").read_text(encoding="utf-8"))
MODEL = LOCAL / "models/qwen3.8-27b-mlx-4bit"
MANIFEST = LOCAL / "models/qwen3.8-27b-mlx-4bit.manifest.json"
CHUNK = 8 * 1024 * 1024


def non_onedrive(path: Path) -> None:
    if any("onedrive" in part.casefold() for part in path.resolve().parts):
        raise RuntimeError("Research compute files must stay outside OneDrive")


def prepare_local() -> None:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("This cache setup requires native Apple silicon")
    non_onedrive(PROJECT)
    non_onedrive(LOCAL)
    paths = {
        "HF_HOME": LOCAL / "huggingface",
        "HF_HUB_CACHE": LOCAL / "huggingface/hub",
        "HF_ASSETS_CACHE": LOCAL / "huggingface/assets",
        "XDG_CACHE_HOME": LOCAL / "xdg-cache",
        "TRANSFORMERS_CACHE": LOCAL / "huggingface/transformers",
        "TMPDIR": LOCAL / "tmp",
        "PIP_CACHE_DIR": LOCAL / "pip-cache",
    }
    for path in paths.values():
        non_onedrive(path)
        path.mkdir(parents=True, exist_ok=True)
    os.environ.update({name: str(path) for name, path in paths.items()})


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for data in iter(lambda: source.read(CHUNK), b""):
            digest.update(data)
    return digest.hexdigest()


def inventory() -> list[dict]:
    files = []
    for path in sorted(MODEL.rglob("*")):
        relative = path.relative_to(MODEL)
        if ".cache" in relative.parts:
            continue
        if path.is_symlink():
            raise RuntimeError(f"Model symlink requires review: {relative}")
        if path.is_file():
            files.append({
                "path": relative.as_posix(),
                "bytes": path.stat().st_size,
                "sha256": _sha(path),
            })
    if not any(row["path"].endswith(".safetensors") for row in files):
        raise RuntimeError("Base model weights are missing")
    if not any(row["path"] == "config.json" for row in files):
        raise RuntimeError("Base model config is missing")
    return files


def verify() -> dict:
    if MANIFEST.is_symlink() or not MANIFEST.is_file() or not MODEL.is_dir():
        raise RuntimeError("Pinned local model snapshot is missing")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if (manifest.get("repo_id"), manifest.get("revision")) != (
            CONFIG["local_model"], CONFIG["local_model_revision"]):
        raise RuntimeError("Base model source or revision differs")
    if inventory() != manifest.get("files"):
        raise RuntimeError("Base model files differ from the pinned manifest")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-files", action="store_true", required=True)
    parser.parse_args()
    identity = verify()
    print(json.dumps({
        "status": "pinned_base_files_verified",
        "repo_id": identity["repo_id"],
        "revision": identity["revision"],
        "model_execution": False,
    }))


if __name__ == "__main__":
    main()
