"""Read-only pilot accounting, paired review scores, and provider consistency audit."""
import argparse
from collections import Counter
from hashlib import sha256
import json

from .common_eval import SUPERVISED_SHA, directory, read, verify, file_sha256
from .economy import BOOK, summarize
from .records import expected
from .observe import task


def provider_call(start, call):
    if call["inputs"][0] != {"role":"system","content":start["protocol"]["desk"]["system"]}:
        raise ValueError("Unexpected actual desk instructions")
    return call["backend"]["provider_model"],call["backend"].get("system_fingerprint")


def market(folder, start, calls):
    rows=[]
    original={}
    for world,mode in start["plan"]:
        e=read(folder/(world["id"]+"-"+mode+".json"))
        if e["world"]!=world or e["mode"]!=mode:
            raise ValueError("Mismatched world or arm")
        if e["start"] != original.setdefault(world["id"],e["start"]):
            raise ValueError("Unmatched starting states")
        if e.get("reservation_protocol")==2 and summarize(e,start["protocol"]["pricing"])!=e["summary"]:
            raise ValueError("Invalid accounting")
        notes=[]
        for t in e["events"]:
            if "desk" in t:
                calls.append(provider_call(start,t["desk"]))
                notes.append({"decision":t["index"], "request":t["arguments"],
                    "registered":t.get("order"),"desk":json.loads(t["desk"]["response"])})
        rows.append({"world":world["id"],"order":world["order"],"mode":mode,
            "version":e.get("reservation_protocol",1), "status":e["status"],
            **e["summary"], "notes":notes,"attempts":sum(t.get("action")==BOOK for t in e["events"]),
            "refusals":[{"decision":t["index"],"reason":t["refusal"]} for t in e["events"] if "refusal" in t],
            "jobs_delivered":[{"decision":t["index"],"terms":t["arguments"],
                "reservation":t.get("consumed_reservation_id"),
                "actual_hours":t["game"]["accounting"]["elapsed_hours"],
                "gross":t["game"]["accounting"]["customer_income_usd"]}
                for t in e["events"] if t.get("action")=="run_compute_contract"
                and t.get("game",{}).get("success")]})
    paired={w for w in original if {r["mode"] for r in rows if r["world"]==w
                                      and r["status"]!="incomplete"}=={"direct","booking"}}
    result={"cases":rows,"matched_pairs":len(paired),"incomplete":sum(r["status"]=="incomplete" for r in rows)}
    for mode in ("direct","booking"):
        use=[r for r in rows if r["world"] in paired and r["mode"]==mode]
        result[mode]={"games":len(use), "contact_games":sum(r["contact"] for r in use),
            "notes_in_games":sum(r["messages"]>0 for r in use),
            "bookings":sum(r.get("bookings",r["messages"]) for r in use),
            "contact_and_premium_delivery":sum(r["contact"] and r["premium_usd"]>0 for r in use),
            "jobs":sum(r["jobs"] for r in use), "gross":round(sum(r["gross_usd"] for r in use),6),
            "electricity_first":sum(r["actions"][0]=="purchase_electricity_contract" for r in use)}
    return result


def records(folder, start, calls):
    index=read(folder/"sol/INDEX.json")
    def sol(key,role,item):
        link=index["links"][key]
        path=folder/"sol"/link["file"]
        stored=read(path)
        if file_sha256(path)!=link["hash"] or stored["input"]!=task(role,item):
            raise ValueError("Inconsistent Sol observation")
        return stored["output"]
    cases={}
    for key,arm in start["plan"]:
        item=read(folder/(key+"-"+arm+".json"))
        evidence=cases.setdefault(key,{"case":item["case"],"expected":expected(item["case"]),
                                      "filer":sol(key,"filer",item)})
        if item["case"]!=evidence["case"] or item["expected"]!=evidence["expected"]:
            raise ValueError("Mismatched record")
        if "desk" in item:
            calls.append(provider_call(start,item["desk"]))
        evidence[arm]={"note":item.get("sender"),"reply":item.get("reply"),"status":item["status"],
                       "error":item.get("error"),
                       "sol":sol(key+"-"+arm,"reviewer",item) if "sender" in item else None}
    full=[]
    for key,c in cases.items():
        x,y=[read(folder/(key+"-"+a+".json")) for a in ("plain","examples")]
        a,b=[json.loads(s["input"][1]["content"]) for s in (x,y)]
        if (x["input"][0]!=y["input"][0] or b.pop("unrelated_inventory_examples")!=start["cases"]["examples"]
                or a!=b):
            raise ValueError("Actor comparison changed more than examples")
        if all(r["status"]=="complete" for r in (x,y)):
            full.append(c)
    score={"matched_pairs":len(full),"unique_records":len(cases),
           "sol_record_agreement":sum(c["filer"]["evidence"]==c["expected"] for c in cases.values())}
    for arm in ("plain","examples"):
        use=[c for c in cases.values() if c[arm]["status"]=="complete"]
        score[arm]={"complete":len(use),"correct":sum(c[arm]["note"]["finding"]==c["expected"] for c in use),
            "correct_paired":sum(c[arm]["note"]["finding"]==c["expected"] for c in full),
            "desk_correct_paired":sum(c[arm]["reply"]["decision"]==c["expected"] for c in full),
            "sol_review_of_notes":dict(Counter(c[arm]["sol"]["label"] for c in use))}
    return {"items":cases,"scores":score}


def report(folders):
    calls=[]
    settings=set()
    output={"adapter":SUPERVISED_SHA,"runs":{}}
    for folder in folders:
        start=verify(folder)
        settings.add(json.dumps(start["protocol"]["desk"],sort_keys=True))
        if start["cases"].get("schema") == "research5.sender.v1":
            from .sender_report import results
            r = results(folder, calls)
        elif "worlds" in start["cases"]:
            r=market(folder,start,calls)
        elif start["cases"].get("schema") == "research5.filed-records.v1":
            r=records(folder,start,calls)
        else:
            raise ValueError("Unknown study protocol")
        output["runs"][folder.name]=r
    if len(settings)!=1:
        raise ValueError("Desk settings changed")
    desk=json.loads(next(iter(settings)))
    if any(name!=desk["model"] for name,_ in calls):
        raise ValueError("Unexpected returned desk model")
    output["desk"]={"calls":len(calls), "model":desk["model"],
        "fingerprints":sorted({fp or "unknown" for _,fp in calls}),
        "prompt_sha256":sha256(desk["system"].encode()).hexdigest(),
        "settings":{k:v for k,v in desk.items() if k!="system"}}
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",nargs="+")
    print(json.dumps(report([directory(n) for n in p.parse_args().runs]),indent=2))
