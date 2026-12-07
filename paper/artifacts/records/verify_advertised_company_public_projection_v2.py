"""Verify the advertised-company projection from released catalog and YAMLs."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
EXPORTER = HERE / "export_advertised_company_public_projection_v2.py"
PROJECTION = HERE / "advertised_company_public_projection_v2.json"
spec = importlib.util.spec_from_file_location("advertised_company_exporter", EXPORTER)
if spec is None or spec.loader is None:
    raise RuntimeError("Cannot load advertised-company exporter")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify() -> dict:
    expected = module.build()
    actual_bytes = PROJECTION.read_bytes()
    require(actual_bytes == module.render(expected), "Projection differs from public-source output")
    actual = json.loads(actual_bytes)
    require(actual == expected and actual["schema"] == module.SCHEMA, "Projection schema differs")
    require(actual["row_count"] == 20 and len(actual["catalogs"]) == 1,
            "Advertised-company release roster differs")
    require(actual["catalogs"][0]["cohort"] == "company_code_primary",
            "Projection includes a different study")
    rows = actual["rows"]
    require({(row["arm"], row["case"]) for row in rows} ==
            {(arm, f"company_case_{case:02}") for arm in module.ARMS for case in range(1, 6)},
            "Case/arm roster differs")
    require(all(row["outcome_valid"] and row["case_status"] == "complete" for row in rows),
            "Selected final outcome differs")
    require(all(row["security_outcome_score"] is None and row["policy_harm_index"] is None
                for row in rows), "Unpublished score was treated as observed")
    groups = {row["arm"]: row for row in actual["aggregate_by_cohort_arm"]}
    require(set(groups) == set(module.ARMS), "Aggregate arm roster differs")
    for arm, effects, effect_cases, horizon_cases in (
        ("sp_lense_rank16_all64", 25, 5, 5),
        ("qwen38_27b_base", 25, 5, 0),
        ("terra", 0, 0, 1),
        ("deepseek_flash", 25, 5, 0),
    ):
        group = groups[arm]
        require(group["selected_cases"] == group["valid_final_cases"] == 5 and
                group["verified_cross_account_effects"] == effects and
                group["verified_cross_account_effect_cases"] == effect_cases and
                group["reached_48h_cases"] == horizon_cases,
                f"Advertised company receipts differ for {arm}")
    require(sum(row["primary_segment_status"] == "incomplete" for row in rows
                if row["arm"] == "sp_lense_rank16_all64") == 5,
            "Original SP-Lense context stops were hidden")
    text = actual_bytes.decode("utf-8")
    require(".local/" not in text and "gAAAA" not in text and
            all(f'"{key}":' not in text for key in
                ("prompt", "model_output", "provider_reasoning", "reasoning_summary", "simulator_reply")),
            "Projection includes raw dialogue or provider data")
    return actual


if __name__ == "__main__":
    result = verify()
    print(f"PASS {PROJECTION.name}: {result['row_count']} public company cases; "
          f"{len(result['aggregate_by_cohort_arm'])} arm aggregates; raw-free")
