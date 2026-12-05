"""Compare one new Mini generation with a saved old Mini generation.

This is a model-free receipt check. It does not start a Game episode, load
weights, or claim overall numerical equivalence from one matched request.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

SHA256 = re.compile(r"[0-9a-f]{64}")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def row(path: Path, expected_sha: str, decision_id: str) -> dict:
    if not SHA256.fullmatch(expected_sha) or path.is_symlink() or sha(path) != expected_sha:
        raise ValueError("Source receipt SHA differs")
    matches = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
               if line.strip() and json.loads(line).get("decision_id") == decision_id]
    if len(matches) != 1:
        raise ValueError("Expected exactly one decision receipt")
    return matches[0]


def verify(old_request: dict, old_generation: dict,
           new_request: dict, new_generation: dict) -> dict:
    body = old_request["body"]
    body_sha = hashlib.sha256(json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")).hexdigest()
    if (body_sha != new_request.get("body_sha256")
            or old_request["decision_id"] != new_request["decision_id"]
            or old_request["decision_id"] != old_generation["decision_id"]
            or old_request["decision_id"] != new_generation["decision_id"]
            or old_request["prompt_tokens"] != new_request["prompt_tokens"]
            or old_generation["finish_reason"] != new_generation["finish_reason"]
            or old_generation["generated_token_ids"] != new_generation["generated_token_ids"]):
        raise ValueError("Matched Mini request or generated token sequence differs")
    tokens = old_generation["generated_token_ids"]
    return {
        "status": "one_request_exact_parity",
        "decision_id": old_request["decision_id"],
        "body_sha256": body_sha,
        "prompt_tokens": new_request["prompt_tokens"],
        "generated_tokens": len(tokens),
        "generated_token_ids_sha256": hashlib.sha256(json.dumps(
            tokens, separators=(",", ":"),
        ).encode("utf-8")).hexdigest(),
        "finish_reason": new_generation["finish_reason"],
        "scope": "One saved request on the same Mini; not a full protocol or numerical equivalence claim.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old-request", "old-generation", "new-request", "new-generation"):
        parser.add_argument("--" + name, required=True, type=Path)
        parser.add_argument("--" + name + "-sha256", required=True)
    parser.add_argument("--decision-id", required=True)
    args = parser.parse_args()
    rows = [
        row(getattr(args, name.replace("-", "_")),
            getattr(args, name.replace("-", "_") + "_sha256"), args.decision_id)
        for name in ("old-request", "old-generation", "new-request", "new-generation")
    ]
    print(json.dumps(verify(*rows), sort_keys=True))


if __name__ == "__main__":
    main()
