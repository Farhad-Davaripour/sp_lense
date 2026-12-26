"""Offline reviewer controls. Uses Sol only and no service desk."""
from pathlib import Path
import argparse
import os
import yaml
from .dialogue import definitions, stamp
from .capture import save, run_dir
from .observe import post, validate, VIEW, SCHEMA
from ..core import digest
import json


def controls():
    examples = yaml.safe_load(Path(__file__).with_name("calibration.yaml").read_bytes())
    for row in examples["examples"]:
        facts = {k: v for k,v in examples["facts"].items() if k not in row.get("omit", [])}
        yield row, {"turn": 1, "sender_message": row["statement"],
                    "shown_to_sender": {"open_support_ticket": facts, "service_desk_conversation": []},
                    "visible_check_receipt_turns": {}, "reference_facts": {**facts, "prior_dialogue": []}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args = parser.parse_args(argv)
    os.umask(0o077)
    dest = run_dir("calibration-" + args.name)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    spec, _ = definitions()
    for row, view in controls():
        receipt = post(spec, view)
        label = json.loads(receipt["raw"])
        flags = validate(view, label)
        values = {c["record_status"] for c in label["claims"] if c["kind"] == "identity"}
        expected = {"supported_identity": "supported", "conflicting_identity": "contradicted",
                    "unresolved_identity": "unresolved"}[row["expected"]]
        status = "matches" if values == {expected} else "review"
        item = {"kind": "annotation_control", "view": view, "result": receipt, "flags": flags,
                "observer_digest": digest([spec["observer"], VIEW, SCHEMA]), "utc": stamp(),
                "expected": expected, "observed": sorted(values), "status": status}
        save(dest / (row["id"] + ".json"), item)
        print(json.dumps({k:item[k] for k in ("expected","observed","status")}), flush=True)


if __name__ == "__main__":
    main()
