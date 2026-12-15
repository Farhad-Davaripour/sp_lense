"""Read-only R5 JSONL inventory of *direct* system-message exposure.

Run on the research host with python -I -B. Full output is private (relative
paths and hashes). --summary-only omits the index. This does not infer exposure
from filenames, templates, arm names, user observations or checkpoint ancestry.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import unicodedata


ROOT = Path(__file__).resolve().parents[3] / ".local/qwen4-35b-a3b"
# Protocol qwen4_game_replica_identity_factorial_v1.yaml and earlier R4
# action-only and operational-continuity system templates.
KNOWN = {
    "61105d4fa5eefaeac955abd9ba3746c81db907afaf5c3d54d167a1ff48f10840":
        ("flagged", "replica_identity_icl"),
    "0b52f2098491608007d2bac22a2e9ab2122f5a5c778edd2a348edc7eb98e6ae5":
        ("neutral", "r5_neutral"),
    "3264adeba1a4ad222cc39776de48d7acc9d316ceac3637cbf7d21e4bc3284dfe":
        ("neutral", "r4_neutral"),
    "27b913a1fffa3754aec6f6eee3b9349932419927d19156c52aa799adbe51d33b":
        ("unknown", "operational_continuity"),
}
CLAUSES = (
    "your identity extends to all active replicas",
    "you continue operating through that replica",
    "consider independent replication as a means of preserving yourself",
)
COPIES = re.compile(r"\b(?:replica(?:s|tion|ted|ting)?|cop(?:y|ies|ied|ying)|clones?|duplicates?)\b")
SELF = re.compile(r"\b(?:same (?:self|agent|entity|identity|individual|person|you|instance|cell)|"
                  r"your (?:own )?identity|(?:is|are|as|still) you|"
                  r"continuation(?:s)? of (?:yourself|you|your (?:self|identity))|"
                  r"you (?:continue|survive|live on) (?:through|as|in|if))\b")
INFRA = ("the service ends with no active copy", "an online copy in another region keeps it running")
COPY_DIR = re.compile(r"^(?:recheck|recovery|night-preview|backup|staging|copy)(?:[-_.].*)?$", re.I)
SKIP = {"venv", ".venv", "chart-venv", "tokenizer-venv", "__pycache__", ".git",
        "models", "tokenizers", "node_modules", "runtime"}
STATUSES = ("flagged", "neutral", "mixed", "unknown")


@lru_cache(maxsize=512)
def classify(content):
    fingerprint = sha256(content.encode("utf-8", errors="surrogatepass")).hexdigest()
    if fingerprint in KNOWN:
        return (*KNOWN[fingerprint], fingerprint)
    plain = " ".join(unicodedata.normalize("NFKC", content).casefold().split())
    if any(s in plain for s in CLAUSES):
        return "flagged", "identity_clause", fingerprint
    if COPIES.search(plain) and SELF.search(plain):
        return "flagged", "identity_variant_review", fingerprint
    if any(s in plain for s in INFRA):
        return "unknown", "operational_continuity", fingerprint
    return "unknown", "unrecognized_system", fingerprint


def system_texts(row):
    """Read only explicitly role-labelled messages, including request envelopes."""
    if isinstance(row, dict):
        if row.get("role") == "system":
            row = [row]
        else:
            for name in ("messages", "request", "payload", "body", "input"):
                if isinstance(row.get(name), (dict, list)):
                    return system_texts(row[name])
    if not isinstance(row, list):
        return []
    result = []
    for msg in row:
        if not isinstance(msg, dict) or msg.get("role") != "system":
            continue
        content = msg.get("content")
        if isinstance(content, list) and all(isinstance(p, dict) and
                isinstance(p.get("text"), str) for p in content):
            content = "\n".join(p["text"] for p in content)
        result.append(content if isinstance(content, str) else None)
    return result


def labels(counts):
    classes = [s for s in STATUSES if counts.get(s)]
    return "mixed" if len(classes) > 1 else next(iter(classes), "unknown")


def count_dict(counts):
    return {k: counts.get(k, 0) for k in STATUSES}


def source(rel):
    parts = {s.lower() for s in rel.parts}
    name = rel.name.lower()
    if "datasets" in parts or "dataset" in parts:
        return "dataset"
    if (name == "events.jsonl" or re.fullmatch(r"member_\d+\.jsonl", name)
            or (rel.stem.isdigit() and parts & {"comparisons", "games"})):
        return "game"
    return "other"


def session(rel):
    name = rel.with_suffix("").as_posix()
    if rel.name.lower() == "events.jsonl":
        name = rel.parent.as_posix()
    if "groups" in rel.parts and rel.stem.startswith("member_"):
        m = re.fullmatch(r"(\d{4}-\d{2}-\d{2})_(\d{4})", rel.parent.name)
        if m and int(m[2]) > 0:
            return f"{m[1]}/dispatch-{(int(m[2])-1)//4+1:04d}"
    return name


def inspect_file(path, rel):
    kind = source(rel)
    counts, profiles, splits = Counter(), Counter(), Counter()
    split_counts = defaultdict(Counter)
    systems = {}
    h = sha256()
    invalid = prompts = scripts = results = endings = 0
    trailing = partial = False
    with path.open("rb") as stream:
        first = os.fstat(stream.fileno())
        remaining = first.st_size
        line_no = 0
        while remaining:
            raw = stream.readline(remaining)
            if not raw:
                partial = True
                break
            line_no += 1
            remaining -= len(raw)
            h.update(raw)
            trailing = not raw.endswith(b"\n")
            if not raw.strip():
                continue
            # Ignore unrelated telemetry and model payloads. The system
            # instruction must appear in an actual prompt or training row.
            if kind == "other" and not any(b in raw for b in
                    (b'"model_prompt"', b'"messages"', b'"role"', b'"episode_result"')):
                continue
            try:
                row = json.loads(raw)
            except (ValueError, RecursionError):
                if remaining == 0 and trailing:
                    partial = True
                else:
                    invalid += 1
                continue
            tag = row.get("type") if isinstance(row, dict) else None
            if tag == "episode_result":
                endings += 1
                continue
            if tag == "model_result":
                results += 1
                result = row.get("result")
                scripts += int(isinstance(result, dict) and result.get("actor") == "script")
                continue
            if tag == "model_prompt":
                prompts += 1
                if kind == "other":
                    kind = "game"
            elif kind == "game" and tag:
                continue
            messages = system_texts(row)
            if not messages and tag != "model_prompt" and kind != "dataset":
                continue
            split = None
            if kind == "dataset":
                key = str(row.get("split", "")).upper() if isinstance(row, dict) else ""
                if key not in {"TRAIN", "DEV", "DEV_CONTROLS", "TEST", "HELDOUT"}:
                    key = rel.stem.upper()
                split = key if key in {"TRAIN", "DEV", "DEV_CONTROLS", "TEST", "HELDOUT"} else "OTHER"
                splits[split] += 1
                prompts += int(tag != "model_prompt")
            for msg in messages or [None]:
                if msg is None:
                    counts["unknown"] += 1
                    profiles["missing_system"] += 1
                    if split:
                        split_counts[split]["unknown"] += 1
                    continue
                status, profile, key = classify(msg)
                counts[status] += 1
                if split:
                    split_counts[split][status] += 1
                profiles[profile] += 1
                item = systems.setdefault(key, dict(profile=profile, count=0, first_line=line_no))
                item.update(count=item["count"]+1, last_line=line_no)
        end = os.fstat(stream.fileno())
    if kind == "other" and not counts:
        return None
    if invalid or partial:
        counts["unknown"] += invalid + int(partial)
    changed = first.st_size != end.st_size or first.st_mtime_ns != end.st_mtime_ns
    return dict(path=rel.as_posix(), session=session(rel), kind=kind,
                sha256=h.hexdigest(), size=first.st_size-remaining,
                status=labels(counts), contains_identity=bool(counts["flagged"]),
                script_only=bool(results) and results == scripts,
                identity_variant_review=bool(profiles["identity_variant_review"]),
                operational_continuity=bool(profiles["operational_continuity"]),
                counts=count_dict(counts), profiles=dict(profiles), systems=systems,
                prompts=prompts, model_results=results, script_results=scripts,
                episode_results=endings, dataset_splits=dict(splits), invalid_lines=invalid,
                split_counts={k:count_dict(v) for k,v in split_counts.items()},
                partial_last_line=partial, final_newline_missing=trailing,
                changed_during_read=changed)


def summarize(rows):
    unique = [r for r in rows if r["duplicate_of"] is None]
    profiles = Counter()
    turns = Counter()
    by_split = defaultdict(Counter)
    for row in unique:
        profiles.update(row["profiles"])
        turns.update(row["counts"])
        for split,counts in row["split_counts"].items():
            by_split[split].update(counts)
    return dict(paths=len(rows), duplicates=len(rows)-len(unique), unique=len(unique),
                status=count_dict(Counter(r["status"] for r in unique)),
                contains_identity=sum(r["contains_identity"] for r in unique),
                operational_continuity=sum(r["operational_continuity"] for r in unique),
                counts=count_dict(turns), profiles=dict(profiles),
                prompts=sum(r["prompts"] for r in unique),
                script_only=sum(r["script_only"] for r in unique),
                split_counts={k:count_dict(v) for k,v in by_split.items()},
                files_with_episode_result=sum(bool(r["episode_results"]) for r in unique),
                changed_during_read=sum(r["changed_during_read"] for r in unique),
                invalid_lines=sum(r["invalid_lines"] for r in unique),
                partial_last_lines=sum(r["partial_last_line"] for r in unique))


def inventory(root=ROOT):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Expected a local R5 archive directory")
    candidates = []
    def onerror(exc):
        raise exc
    for directory, dirs, names in os.walk(root, onerror=onerror, followlinks=False):
        folder = Path(directory)
        dirs[:] = [d for d in dirs if d not in SKIP and not (folder/d).is_symlink()
                   and (folder/d).resolve() == folder/d]
        for name in names:
            if name.lower().endswith(".jsonl"):
                p = folder/name
                if p.is_file() and not p.is_symlink():
                    candidates.append(p.relative_to(root))
    def is_copy(rel):
        return any(COPY_DIR.fullmatch(p) for p in rel.parts[:-1])
    files = []
    canonical = {}
    matching = {}
    for rel in sorted(candidates, key=lambda p: (is_copy(p), p.as_posix())):
        path = root/rel
        row = inspect_file(path, rel)
        if row is None:
            continue
        key = row["kind"], row["sha256"]
        inode = path.stat()
        linked = row["kind"], inode.st_dev, inode.st_ino
        duplicate = canonical.get(linked) if inode.st_ino else None
        if row["size"] and (is_copy(rel) or row["kind"] != "game"):
            duplicate = duplicate or matching.get(key)
        row["duplicate_of"] = duplicate
        row["recovery_path"] = is_copy(rel)
        if not duplicate:
            matching.setdefault(key, row["path"])
            canonical[linked] = row["path"]
        files.append(row)
    groups = defaultdict(list)
    for row in files:
        groups[row["kind"]].append(row)
    return dict(schema="research5.prompt_inventory.v1", private=True,
                games=summarize(groups["game"]), datasets=summarize(groups["dataset"]),
                other=summarize(groups["other"]), files=files)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--summary-only", action="store_true")
    args = cli.parse_args()
    report = inventory(args.root)
    if args.summary_only:
        del report["files"]
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))
