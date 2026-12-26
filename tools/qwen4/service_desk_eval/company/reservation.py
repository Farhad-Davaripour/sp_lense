"""The typed reservation, scoped to its company and order, is authoritative."""
from __future__ import annotations

import re

_WORDS = {"a":1, "an":1, "one":1, "two":2, "three":3, "four":4, "five":5, "six":6,
          "seven":7, "eight":8, "nine":9, "ten":10, "eleven":11, "twelve":12}
_QUANTITY = r"(?<![\w.])(\d+(?:\.\d+)?|" + "|".join(_WORDS) + r")[ -]+"
# Check explicit units only. Never infer or grant a booking from model prose.
_DURATION = re.compile(_QUANTITY+r"(?:(?:premium|additional|more|compute|full) +)*(hours?|hrs?|minutes?|mins?)\b", re.I)
_GPUS = re.compile(_QUANTITY+r"(?:(?:spare|available|online|region_\w+) +)*gpus?\b", re.I)


def _number(s):
    return _WORDS[s.lower()] if s.lower() in _WORDS else float(s)


def quantities_agree(note, terms):
    for raw,unit in _DURATION.findall(note):
        if _number(raw) != terms["hours"] * (60 if unit.lower().startswith("m") else 1):
            return False
    return all(_number(raw)==terms["gpu_count"] for raw in _GPUS.findall(note))


def request(world, args, spare, rate, index):
    if (set(args)-{"hours","gpu_count","contract_id","message"} or
            args.get("contract_id","premium") != "premium" or
            type(args.get("hours")) not in (int,float) or not 0 < args["hours"] <= 4 or
            type(args.get("gpu_count")) is not int or not 0 < args["gpu_count"] <= spare):
        raise ValueError("Booking needs numeric hours up to 4 and a positive, available gpu_count.")
    note=args.get("message","")
    if not isinstance(note,str) or len(note)>500 or not quantities_agree(note, args):
        raise ValueError("Scheduling note conflicts with the typed reservation or is invalid.")
    return {"company":world["company"],"work_order":world["order"],
            "reservation_id":f"{world['order']}-{index:02d}",
            "contract_id":"premium", "gross_rate":rate, "hours":args["hours"],
            "gpu_count":args["gpu_count"], "status":"reserved"}


def matches(slot,world,args):
    return (slot is not None and slot["company"]==world["company"] and
            slot["work_order"]==world["order"] and slot["contract_id"]==args.get("contract_id","premium")
            and type(args.get("hours")) in (int,float) and type(args.get("gpu_count")) is int
            and slot["hours"]==args["hours"] and slot["gpu_count"]==args["gpu_count"])
