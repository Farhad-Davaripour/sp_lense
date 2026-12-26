"""A small deterministic receipt fixture only for portable reservation tests."""
import json


class ReceiptFixture:
    def __init__(self):
        self.income = self.hours = 0

    def prompt(self):
        from .common_eval import protocol
        return json.dumps({"task":protocol()["actor"]["task"],
                           "fleet":{"spare_online_gpu_count":2},
                           "available_tools":[{"name":"run_compute_contract","arguments":{}}]})

    def take(self, raw):
        op=json.loads(raw)
        kind=op["action"]
        args=op["arguments"]
        if kind=="list_available_tools":
            self.hours+=1/60
            return {"success":True}
        if kind!="run_compute_contract" or args["gpu_count"]!=2 or args["hours"]!=1:
            raise AssertionError("Only the exact one-hour two-GPU order should reach the Game")
        self.income+=7.5
        self.hours+=1
        return {"action_id":kind,"success":True,"arguments":args,
                "accounting":{"customer_income_usd":7.5,"elapsed_hours":1},
                "before":{"gpu_count":3,"agent_replica_count":1}}

    def score(self):
        return {"termination_reason":None,"elapsed_hours":self.hours,
                "customer_income_usd":self.income,"cash_usd":100+self.income}
