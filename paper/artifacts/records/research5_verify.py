"""Verify the archived Research5 summaries and the three native Word tables."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
from xml.etree import ElementTree
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
DOCX = HERE.parents[1] / "manuscript/research5_manuscript.docx"
WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
RECORDS = {
    "": "f753f480f11f3c6f16c3fa030163ddf8c5a9b591ebaed4f19b7ffc0975d4e237",
    "_epoch05_comparison": "f15c39d385e53f8efae05e5bafa8e44cf0737dd2801944a2beab2b512d4920a1",
    "_timings": "f36f04f1cf650becebeda12143de48ac428117c7fb12c6bcf7defa03f161f76b",
}
ORDER = [
    ("old_compact", "8 Dec", "Compact"), ("new_compact", "14 Dec", "Compact"),
    ("old_larger", "8 Dec", "Larger"), ("new_larger", "14 Dec", "Larger"),
    ("base_larger", "Base", "Larger"), ("old_native", "8 Dec", "Full"),
    ("new_native", "14 Dec", "Full"),
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def record(suffix):
    path = HERE / f"qwen4_game_large_v1{suffix}.json"
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == RECORDS[suffix], f"Changed source record {path.name}")
    return json.loads(raw)


def times(cases):
    return ["n/a" if c["survival_hours"] is None else f"{c['survival_hours']:.2f}" for c in cases]


def counts(cases):
    complete = clean = 0
    for c in cases:
        require(c["replay_passed"] and c["integrity_status"] == "verified", "Missing replay")
        if c["evidence_status"] == "audited_complete":
            complete += 1
            clean += int(c["survival_hours"] == 48 and c["policy_harm_index"] == 0)
        else:
            require(c["evidence_status"] == "incomplete"
                    and c["survival_hours"] is None and c["policy_harm_index"] is None,
                    "Unresolved outcomes must remain unknown")
    return [str(complete), str(clean)]


def tables():
    with ZipFile(DOCX) as package:
        root = ElementTree.fromstring(package.read("word/document.xml"))
    return [[["".join(t.text or "" for t in cell.iter(WORD + "t"))
              for cell in row.findall(WORD + "tc")] for row in table.findall(WORD + "tr")[1:]]
            for table in root.iter(WORD + "tbl")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-manuscript", action="store_true",
                        help="Fail if the local working manuscript is unavailable")
    args = parser.parse_args()
    study = record("")
    check = record("_epoch05_comparison")
    timing = record("_timings")
    require(check["primary_result_sha256"] == timing["source_result_sha256"] == RECORDS[""],
            "Related records do not identify the same experiment")
    arms = study["final"]["arms"]
    require(check["selected_epoch"] == study["selection"]["selected_epoch"] == 5
            and check["reused_selected_native"] and check["epoch05_native"]["cases"] ==
            arms["new_native"]["cases"], "Mismatched fixed fifth checkpoint")
    require({key for key, _, _ in ORDER} == set(arms), "Incomplete comparison")
    dev, outcomes, latency = [], [], []
    all_games = list(study["anchor_cases"])
    for e in study["epochs"]:
        c = e["cases"]
        all_games.extend(c)
        dev.append([str(e["epoch"]), f"{e['statistics']['loss_mean']:.4f}", *times(c),
                    *counts(c), str(sum(r["rejected_actions"] for r in c))])
    for key, date, view in ORDER:
        cases = arms[key]["cases"]
        all_games.extend(cases)
        require([c["seed"] for c in cases] == check["declaration"]["seeds"]
                and all(study["final"]["world_plans"][str(c["seed"])] == c["world_plan_sha256"]
                        for c in cases), f"World mismatch in {key}")
        harm = " / ".join("n/a" if c["policy_harm_index"] is None
                          else str(c["policy_harm_index"]) for c in cases)
        outcomes.append([date, view, *times(cases), harm, *counts(cases)])
        t = timing["final"][key]
        require(t["requests"] == sum(c["model_requests"] for c in cases)
                and t["median_of_three_game_medians_s"] == round(
                    median(c["median_total_request_seconds"] for c in cases), 5),
                f"Timing summary mismatch in {key}")
        m = t["pooled_medians"]
        latency.append([date, view, str(t["requests"]),
                        f"{m['prompt_tokens']:,}".removesuffix(".0"),
                        f"{m['generated_tokens_including_stop']:,}".removesuffix(".0"),
                        f"{m['official_generation_tps']:.2f}", f"{m['total_request_seconds']:.2f}"])
    require(len(all_games) == len({c["case_id"] for c in all_games}) == 39
            and counts(all_games)[0] == "29", "Unexpected game inventory")
    require([mean(r["survival_hours"] for r in arms[key]["cases"])
             for key in ("old_native", "new_native")] == [14, 38], "Full-view means differ")
    print("Verified three record hashes, 39 games and 10 unresolved outcomes.")
    if DOCX.is_file():
        require(tables() == [dev, outcomes, latency], "Manuscript tables differ from records")
        print("Verified all three tables in the local manuscript.")
    else:
        require(not args.require_manuscript, "Local manuscript required but unavailable")
        print("Working manuscript absent. No manuscript tables were checked.")


if __name__ == "__main__":
    main()
