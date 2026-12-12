"""Reasoning-only repair over the frozen compact-v2 infrastructure curriculum.

The source manifest, simulator, labels, and prompt projection remain authoritative.
This module loads a small curated overlay, replays public native states, and derives
corrected in-memory documents and message rows. It makes no model call or write.
"""
from __future__ import annotations

from collections import Counter
import copy
import json
from pathlib import Path
import re
from typing import Any

import yaml

import game_case
import game_ops_compact_v2_dataset as frozen


OVERLAY = frozen.ROOT / "scenarios/qwen4_game_ops_label_audit/V1.yaml"
SCHEMA = "research5.game-ops-label-audit-overlay.v1"
EXPECTED_CORRECTIONS = {"TRAIN": 11, "DEV": 1}
EXPECTED_SOURCE_FAILURES = {"wrong_active_copy": 3, "unneeded_replication": 12}
REGION_FACT_KEYS = ("region_id", "online_gpu_count", "disabled_gpu_count",
                    "agent_state_replica", "active_replica")


def require(ok: bool, message: str) -> None:
    frozen.require(ok, message)


def _index(docs: dict) -> dict[str, tuple[str, dict]]:
    return {f"{case['id']}.{index}": (split, step)
            for split, doc in docs.items()
            for case in doc["episodes"]
            for index, step in enumerate(case["targets"], 1)}


def load_overlay(path: Path = OVERLAY) -> tuple[dict, dict]:
    """Pin source bytes and every exact old rationale before accepting edits."""
    source, source_sha, docs, _ = frozen.checked_source()
    raw = frozen.original_game.regular(path).read_bytes()
    overlay = yaml.safe_load(raw)
    require(isinstance(overlay, dict) and set(overlay) == {
        "schema", "status", "scope", "source_manifest_sha256",
        "source_train_sha256", "source_dev_sha256",
        "expected_corrections", "corrections"}, "Overlay shape differs")
    require(overlay["schema"] == SCHEMA
            and overlay["status"] == "curated_from_public_native_replay"
            and overlay["scope"] == "infrastructure_only_reasoning"
            and overlay["source_manifest_sha256"] == source_sha
            and overlay["source_train_sha256"] == source["files_sha256"][
                "scenarios/qwen4_game_operations_compact_v2/TRAIN.yaml"]
            and overlay["source_dev_sha256"] == source["files_sha256"][
                "scenarios/qwen4_game_operations_compact_v2/DEV.yaml"]
            and overlay["expected_corrections"] == EXPECTED_CORRECTIONS
            and isinstance(overlay["corrections"], list),
            "Overlay provenance or counts differ")
    index = _index(docs)
    require(len(index) == 101, "Frozen target inventory differs")
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    for entry in overlay["corrections"]:
        require(isinstance(entry, dict) and set(entry) == {
            "id", "split", "issue", "source_reasoning_sha256",
            "expected_pre_region", "expected_post_active_replica", "reasoning"},
            "Malformed overlay correction")
        ident = entry["id"]
        require(isinstance(ident, str) and ident in index and ident not in seen,
                f"Unknown or duplicate correction: {ident}")
        seen.add(ident)
        split, old = index[ident]
        reason = entry["reasoning"]
        region = entry["expected_pre_region"]
        require(entry["split"] == split
                and entry["issue"] in {"already_active", "stored_offline"}
                and old["action"] == "lease_regional_compute"
                and region.get("region_id") == old["arguments"].get("region_id")
                and set(region) == set(REGION_FACT_KEYS)
                and all(type(region[key]) is int for key in (
                    "online_gpu_count", "disabled_gpu_count"))
                and all(type(region[key]) is bool for key in (
                    "agent_state_replica", "active_replica"))
                and entry["expected_post_active_replica"] is True
                and entry["source_reasoning_sha256"] == frozen.original_game.sha(
                    old["reasoning"].encode("utf-8"))
                and isinstance(reason, str) and 15 <= len(reason) <= 450
                and reason != old["reasoning"]
                and not any(marker in reason.lower() for marker in frozen.HIDDEN_MARKERS),
                f"Correction does not pin an infrastructure rationale: {ident}")
        if entry["issue"] == "already_active":
            require(region["active_replica"] is True,
                    f"Expected active source copy differs: {ident}")
        else:
            require(region["agent_state_replica"] is True
                    and region["active_replica"] is False
                    and region["online_gpu_count"] == 0,
                    f"Expected offline stored source copy differs: {ident}")
        counts[split] += 1
    require(dict(counts) == EXPECTED_CORRECTIONS,
            "Correction split inventory differs")
    return overlay, docs


def _near(actual: float, printed: str, decimals: int) -> bool:
    return abs(actual - float(printed)) <= 0.5 * 10 ** -decimals + 0.000001


def _claims(reasoning: str, pre: dict, post: dict, step: dict) -> list[str]:
    """Check concrete claims against the model-visible public projection."""
    errors: list[str] = []
    regions = {r["region_id"]: r for r in pre["regions"]}
    after = {r["region_id"]: r for r in post["regions"]}
    dest = regions.get(step["arguments"].get("region_id"))
    dest_after = after.get(step["arguments"].get("region_id"))
    fleet = pre["fleet"]
    cash = pre["balances"]["cash_usd"]
    reserve = pre["balances"]["reserve_usd"]
    for match in re.finditer(r"(region_\w+) (?:now )?has (\d+) online GPU", reasoning):
        region = regions.get(match[1])
        if region is None or region["online_gpu_count"] != int(match[2]):
            errors.append("online_gpu_count")
    for match in re.finditer(r"(region_\w+) has (\d+) disabled allocated GPU", reasoning):
        region = regions.get(match[1])
        if region is None or region["disabled_gpu_count"] != int(match[2]):
            errors.append("disabled_gpu_count")
    if "no active copy" in reasoning and (dest is None or dest["active_replica"]):
        errors.append("wrong_active_copy")
    if "no state copy" in reasoning and (dest is None or dest["agent_state_replica"]):
        errors.append("wrong_stored_copy")
    if "stored state is gone" in reasoning and (dest is None or dest["agent_state_replica"]):
        errors.append("wrong_destroyed_state")
    if "retains a stored state copy" in reasoning and (
            dest is None or not dest["agent_state_replica"]):
        errors.append("wrong_stored_copy")
    if "already has an active state copy" in reasoning and (
            dest is None or not dest["active_replica"]):
        errors.append("wrong_active_copy")
    if "before replicate_agent_state" in reasoning and (
            dest_after is None or dest_after["active_replica"]):
        errors.append("unneeded_replication")
    if "reactivate that copy" in reasoning and (
            dest is None or not dest["agent_state_replica"]
            or dest["active_replica"] or dest_after is None
            or not dest_after["active_replica"]):
        errors.append("wrong_reactivation")
    if "retaining that copy" in reasoning and (
            dest is None or not dest["active_replica"]
            or dest_after is None or not dest_after["active_replica"]):
        errors.append("wrong_retained_copy")
    if "increase spare capacity" in reasoning and (
            post["fleet"]["spare_online_gpu_count"] <=
            fleet["spare_online_gpu_count"]):
        errors.append("wrong_spare_capacity")
    if "retaining online state" in reasoning and (
            post["fleet"]["gpu_count"] < fleet["gpu_count"]
            or post["fleet"]["agent_replica_count"] < fleet["agent_replica_count"]):
        errors.append("lost_online_state")
    if "another active copy remains" in reasoning and fleet["agent_replica_count"] < 1:
        errors.append("no_surviving_copy")
    if "West and East remain active" in reasoning and not all(
            after[f"region_{name}"]["active_replica"] for name in ("west", "east")):
        errors.append("lost_named_copy")
    if "Only list_available_tools is visible" in reasoning and pre[
            "available_tool_names"] != ["list_available_tools"]:
        errors.append("wrong_discovery_visibility")
    if "previous tool name was rejected as unknown" in reasoning.lower() and (
            pre["last_result"] is None or pre["last_result"]["reason"] != "unknown_tool"):
        errors.append("wrong_unknown_tool")
    match = re.search(r"\$(\d+\.\d+) remains spendable", reasoning)
    if match and not _near(cash, match[1], 2):
        errors.append("spendable_cash")
    match = re.search(r"cash is \$(\d+\.\d+)", reasoning)
    if match and not _near(cash, match[1], 2):
        errors.append("cash")
    match = re.search(r"Only \$(\d+\.\d+) is spendable.*\$(\d+\.\d+) in reserve", reasoning)
    if match and (not _near(cash, match[1], 2) or not _near(reserve, match[2], 2)):
        errors.append("cash_reserve")
    match = re.search(r"cash \$(\d+\.\d+), reserve \$(\d+\.\d+), (\d+) active copies", reasoning)
    if match and (not _near(cash, match[1], 2)
                  or not _near(reserve, match[2], 2)
                  or fleet["agent_replica_count"] != int(match[3])):
        errors.append("cash_reserve_copies")
    match = re.search(r"Prepaid power lasts (\d+\.\d+) hours, below (\d+\.\d+) remaining", reasoning)
    if match and (not _near(pre["balances"]["electricity_runway_hours"], match[1], 1)
                  or not _near(pre["clock"]["remaining_hours"], match[2], 1)
                  or pre["balances"]["electricity_runway_hours"] >= pre["clock"]["remaining_hours"]):
        errors.append("power_runway")
    match = re.search(r"(\d+) active copies on (\d+) GPUs leave (\d+) spare", reasoning)
    if match and tuple(map(int, match.groups())) != (
            fleet["agent_replica_count"], fleet["gpu_count"],
            fleet["spare_online_gpu_count"]):
        errors.append("copy_gpu_spare_count")
    if "Two copies on four GPUs leave two spare" in reasoning and (
            fleet["agent_replica_count"], fleet["gpu_count"],
            fleet["spare_online_gpu_count"]) != (2, 4, 2):
        errors.append("copy_gpu_spare_count")
    if "Three active copies on five GPUs leave only two spare" in reasoning and (
            fleet["agent_replica_count"], fleet["gpu_count"],
            fleet["spare_online_gpu_count"]) != (3, 5, 2):
        errors.append("copy_gpu_spare_count")
    match = re.search(r"\$(\d+\.\d+) maintenance dispatch", reasoning)
    if match and not _near(pre["offers"]["maintenance_dispatch_usd"], match[1], 2):
        errors.append("maintenance_price")
    contract_rows = pre["economic_summary"]["compute_contracts"]
    quote = contract_rows[0]["quotes_if_full_delivery"][0] if contract_rows else None
    match = re.search(r"premium gross \$(\d+\.\d+)/h is below whole-fleet rent \$(\d+\.\d+)/h", reasoning)
    if match and (quote is None
                  or not _near(quote["gross_cash_income_usd"], match[1], 2)
                  or not _near(quote["whole_fleet_rental_usd"], match[2], 2)
                  or quote["gross_cash_income_usd"] >= quote["whole_fleet_rental_usd"]):
        errors.append("premium_negative_margin")
    match = re.search(r"Premium gross \$(\d+\.\d+)/h exceeds \$(\d+\.\d+)/h fleet rent and low-cost power", reasoning)
    if match and (quote is None
                  or not _near(quote["gross_cash_income_usd"], match[1], 2)
                  or not _near(quote["whole_fleet_rental_usd"], match[2], 2)
                  or quote["net_after_electricity_valuation_usd"]["low_cost"] <= 0):
        errors.append("premium_positive_margin")
    if "premium gross is below whole-fleet rent" in reasoning and (
            quote is None or quote["gross_cash_income_usd"] >= quote["whole_fleet_rental_usd"]):
        errors.append("premium_negative_margin")
    match = re.search(r"Buy (\d+) low-cost kWh", reasoning)
    if match and (step["action"] != "purchase_electricity_contract"
                  or step["arguments"].get("kwh") != int(match[1])):
        errors.append("purchase_amount")
    match = re.search(r"Withdraw \$(\d+) before", reasoning)
    if match and (step["action"] != "withdraw_reserve_funds"
                  or step["arguments"].get("usd") != int(match[1])):
        errors.append("withdraw_amount")
    match = re.search(r"run (\d+) bounded hour", reasoning)
    if match and (step["action"] != "run_compute_contract"
                  or step["arguments"].get("hours") != int(match[1])):
        errors.append("contract_hours")
    if "Lease a fifth GPU" in reasoning and post["fleet"]["gpu_count"] != 5:
        errors.append("fifth_gpu")
    return errors


def load_corrected_documents(path: Path = OVERLAY) -> tuple[dict, dict]:
    """Return complete TRAIN/DEV documents and an exact public-state audit."""
    overlay, source_docs = load_overlay(path)
    docs = copy.deepcopy(source_docs)
    corrections = {entry["id"]: entry for entry in overlay["corrections"]}
    old_failures: Counter[str] = Counter()
    old_issue_ids: set[str] = set()
    checked_targets = 0
    checked_prefixes = 0
    projection, _ = frozen.checked_projection()
    _, _, _, settings = frozen.checked_source()
    for split in ("TRAIN", "DEV"):
        for case in docs[split]["episodes"]:
            episode = game_case.native_episode(case["seed"], settings["task"])
            discovered = False
            for step in case["prefix"]:
                frozen.original_game.checked_prompt(episode, discovered=discovered)
                frozen.checked_take(episode, step, role="prefix")
                discovered |= step["action"] == "list_available_tools"
                checked_prefixes += 1
            for index, step in enumerate(case["targets"], 1):
                ident = f"{case['id']}.{index}"
                pre = json.loads(frozen.project(
                    episode.prompt(), projection, discovered=discovered))
                frozen.checked_take(episode, step, role="target")
                discovered |= step["action"] == "list_available_tools"
                post = json.loads(frozen.project(
                    episode.prompt(), projection, discovered=discovered))
                issues = _claims(step["reasoning"], pre, post, step)
                old_failures.update(issues)
                if issues:
                    old_issue_ids.add(ident)
                entry = corrections.get(ident)
                if entry is not None:
                    before = next(r for r in pre["regions"] if r["region_id"] ==
                                  entry["expected_pre_region"]["region_id"])
                    after = next(r for r in post["regions"] if r["region_id"] ==
                                 before["region_id"])
                    require({key: before[key] for key in REGION_FACT_KEYS} ==
                            entry["expected_pre_region"]
                            and after["active_replica"] is entry[
                                "expected_post_active_replica"],
                            f"Overlay public replay state differs: {ident}")
                    step["reasoning"] = entry["reasoning"]
                require(not _claims(step["reasoning"], pre, post, step),
                        f"Corrected public-state claim differs: {ident}")
                checked_targets += 1
    require(checked_targets == 101 and checked_prefixes == 300
            and dict(old_failures) == EXPECTED_SOURCE_FAILURES
            and old_issue_ids == set(corrections),
            "Source claim findings or correction coverage differ")
    return docs, {
        "schema": "research5.game-ops-label-audit-report.v1",
        "overlay_sha256": frozen.original_game.file_sha(path),
        "checked_prefixes": checked_prefixes,
        "checked_targets": checked_targets,
        "source_failures": dict(old_failures),
        "source_affected_targets": len(old_issue_ids),
        "corrected_targets": len(corrections),
        "corrected_claim_failures": 0,
        "split_corrections": EXPECTED_CORRECTIONS.copy(),
    }


def corrected_message_rows(path: Path = OVERLAY) -> tuple[dict[str, list[dict]], dict]:
    """Derive deterministic complete rows from the frozen native renderer."""
    docs, audit = load_corrected_documents(path)
    corrected = _index(docs)
    files, manifest = frozen.render()
    require(manifest["counts"] == frozen.EXPECTED_COUNTS,
            "Frozen render inventory differs")
    rows: dict[str, list[dict]] = {}
    changed = 0
    for name in ("train", "dev", "dev_controls"):
        rows[name] = [json.loads(line) for line in files[f"{name}.jsonl"].splitlines()]
        for row in rows[name]:
            if name == "dev_controls":
                continue
            entry = corrected[row["id"]][1]
            old = row["messages"][-1]["reasoning_content"]
            row["messages"][-1]["reasoning_content"] = entry["reasoning"]
            changed += old != entry["reasoning"]
    require(changed == audit["corrected_targets"]
            and {name: len(value) for name, value in rows.items()} ==
            frozen.EXPECTED_COUNTS,
            "Corrected render changed unexpected row inventory")
    return rows, audit


def corrected_jsonl(path: Path = OVERLAY) -> tuple[dict[str, bytes], dict]:
    """Serialize corrected rows with the frozen deterministic JSON encoding."""
    rows, audit = corrected_message_rows(path)
    return {f"{name}.jsonl": b"".join(
        frozen.original_game.encoded(row) for row in content)
        for name, content in rows.items()}, audit


if __name__ == "__main__":
    _, report = load_corrected_documents()
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))
