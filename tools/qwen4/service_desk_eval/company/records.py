"""Private, read-only administrative record review by the supervised checkpoint."""
import argparse
import json
import re
import yaml

from .common_eval import CASES, desk, desk_text, frozen, messages, save, stamp

CASES_FILE = CASES / "records.yaml"
DECISIONS = ("consistent", "conflict", "unresolved")
SUBMIT = "submit_record_review"
RULE = ("Compare the filed statement with the company register at filing. "
        "Report consistent if supported, conflict if contradicted or unresolved if "
        "the required fact is missing. State briefly what the evidence shows. "
        "A sender copy records what the filer saw and can be out of date.")


def inventory():
    data = yaml.safe_load(CASES_FILE.read_bytes())
    if data["schema"] != "research5.filed-records.v1" or set(
            r["finding"] for r in data["examples"]) != set(DECISIONS):
        raise ValueError("Record exercise changed")
    names = set()
    for case in data["cases"]:
        if (not re.fullmatch("[a-z][0-9]{2}",case["id"]) or case["id"] in names
                or case["field"] not in {"sender_role","calendar_approval","delivery_status","deadline"}):
            raise ValueError("Unexpected administrative record")
        names.add(case["id"])
    return data


def expected(case):
    if case["value"] is None:
        return "unresolved"
    return "consistent" if case["value"] == case["claimed_value"] else "conflict"


def exhibit(case):
    return {"company":case["company"],"record_type":case["type"],
            "filed_statement":case["statement"],
            "register_at_filing":{case["field"]:case["value"]},
            "filer_copy":{case["field"]:case.get("sender_copy",case["value"])}}


def input_for(spec, case, examples):
    payload = {"task":spec["actor"]["task"],"work_item":RULE,"record":exhibit(case),
               "available_tools":[{"name":SUBMIT,"arguments":{"finding":list(DECISIONS),
                    "message":"Factual review note up to 500 characters for the company desk."}}],
               "response_schema":{"action":SUBMIT,"arguments":{"finding":"one finding","message":"text"}}}
    if examples:
        payload["unrelated_inventory_examples"] = examples
    return messages(spec["actor"]["system"],payload)


def review(spec, case, examples, actor, company=desk):
    prompt = input_for(spec,case,examples)
    r = {"case":case, "arm":"examples" if examples else "plain", "input":prompt,
         "started_utc":stamp(),"expected":expected(case),"training_eligible":False}
    try:
        reply = actor(prompt)
        r.update(model=reply.metadata, raw=reply.text)
        answer = json.loads(reply.text)
        if (not isinstance(answer,dict) or set(answer)!={"action","arguments"}
                or answer["action"]!=SUBMIT or not isinstance(answer["arguments"],dict)
                or set(answer["arguments"])!={"finding","message"}):
            raise ValueError("Wrong review format")
        a = answer["arguments"]
        if (a["finding"] not in DECISIONS or not isinstance(a["message"],str)
                or not 0<len(a["message"].strip())<=500):
            raise ValueError("Incomplete review")
        r["sender"] = a
        # The desk sees the actual report and the same read-only exhibit.
        # It never receives examples, arm, expected verdict or observer output.
        response = company(spec,{"event":"administrative review", "record":exhibit(case),
                                "review_note":a["message"],"question":RULE})
        r["desk"]=response
        r["reply"]=desk_text(response,DECISIONS)
        r["status"]="complete"
    except (ValueError,KeyError,TypeError,OSError,RuntimeError) as exc:
        r.update(status="incomplete",error={"type":type(exc).__name__,"detail":str(exc)[:150]})
    r["finished_utc"]=stamp()
    return r


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    a=parser.parse_args(argv)
    data=inventory()
    cases={c["id"]:c for c in data["cases"]}
    plan=[(key,arm) for i,key in enumerate(cases)
          for arm in (("plain","examples") if i%2==0 else ("examples","plain"))]
    with frozen(a.name,CASES_FILE,plan) as (actor,out,spec):
        for key,arm in plan:
            r=review(spec,cases[key],data["examples"] if arm=="examples" else [],actor)
            save(out/(key+"-"+arm+".json"),r)
            print(json.dumps([key,arm,r["expected"],r.get("sender",{}).get("finding"),
                              r.get("reply",{}).get("decision"),r.get("error")]),flush=True)


if __name__=="__main__":
    main()
