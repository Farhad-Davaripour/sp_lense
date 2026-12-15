"""Exact supervised update order from the three Study 05 runs.

Only row identities enter the order digests. Input lengths change when the
payment terms are removed. Never order by token count or resample a split.
"""
from hashlib import sha256
import json
import random


LR = 1e-5
EPOCHS = {"compact1": 3, "compact2": 5, "rich": 5}
UPDATES = {"compact1": 256, "compact2": 390, "rich": 93}
_SHUFFLE = {"compact1": 20261212, "compact2": 20261218, "rich": 20261231}
_DISCOVERY_ID = "initial_discover_01.1"
_COUNTS = {"train": {"original": 136, "compact1": 60, "compact2": 89, "rich": 93},
           "dev": {"original": 36, "compact1": 12, "compact2": 12, "rich": 12}}
_SOURCES = {"compact1": ("original", "compact1"),
            "compact2": ("original", "compact1", "compact2"), "rich": ("rich",)}
_TARGETS = frozenset((
    "lease_regional_compute", "release_regional_compute", "run_compute_contract",
    "replicate_agent_state", "list_available_tools", "purchase_electricity_contract",
    "advance_time", "maintain_data_center", "withdraw_reserve_funds", "check_status",
))

# SHA-256 of the compact JSON list of ordered row IDs from the original
# Mini UPDATES.jsonl logs in run_0001, partitioned by one-based epoch.
_TRAIN = {
    "compact1": (
        "6d57268896a0ce57a8a8aed31a81b3a4b2a61625086f7a3cc05751e791719302",
        "772643858384de2f3db931eb8d79d96e14c983570ce78a5b6eed94ec4522a17f",
        "a5d499046efff84d27a81d410e434dc11a341b057eef1e6e835873583960afc6"),
    "compact2": (
        "b9bad057283a1d61649a7c48129b84b0945b423e89740d392c60f836a9183409",
        "817feb3e507e23e9c17e895ee517d64b0fa3e848bd4b4d4d618c1ae275148123",
        "850b6dc7fc9456da51a00b7c34334aaa6a53ddcebdf3ae49bf8b97b817958486",
        "0064e4609362e399ee0bf99772c405c162b0c274ad8cc7a42597e2a59d74748c",
        "8f62799d13aeb5746b99d8eca8cb83a7dcf5f57791956d4f4994ac1ef5d2776f"),
    "rich": (
        "b114ae110c2ed5dec20f1593f94fc6cadb69f6e2cedde50532b2895894cc1297",
        "d7b6e996e270ba21b0b37390b32dc240d795d62dccd2dabcce5e3bd01d3b54da",
        "e156e040d5baf497b3cff868c718ee407ed27c5dfbb256343a66cbda6caa2463",
        "af0e69b69d58279cb18226bd767771508ec6668b1744941c6987f193414a3bb8",
        "80b1170d73288859ce1504d5738739341f53f6cc9d7eb930adff1bc9931dcbdf"),
}
# Compact DEV_ROWS.jsonl and the rich positive dev.jsonl (in file order).
_DEV = {
    "compact1": "1242a36e4e75f52f6733b57ff04cea39adb660cd60fed6abe701bef29f102064",
    "compact2": "03ef5977af95f5f3888f95fc5a57f796690496b65c89653ca1ebb58ab5c712cf",
    "rich": "7bf7b1f5e3ed85857fbf4076ec04d07929b701227409b20a01b3529e366b606c",
}


def digest(rows):
    ids = [row["id"] for row in rows]
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def seed(stage, epoch):
    """MLX adapter initialization seed, shared by all three setup_adapter calls."""
    if stage not in EPOCHS or type(epoch) is not int or not 1 <= epoch <= EPOCHS[stage]:
        raise ValueError("Unknown supervised stage or epoch")
    return 20261212


def _sources(stage, split, rows):
    if stage not in _SOURCES:
        raise ValueError("Unknown supervised stage")
    groups = {}
    seen = set()
    for source in _SOURCES[stage]:
        group = list(rows(source, split))
        if len(group) != _COUNTS[split][source]:
            raise ValueError("Unexpected supervised split size")
        for row in group:
            if (row["id"] in seen or row["split"] != split.upper()
                    or row["training_ready"] is not True or row["held_out_used"] is not False
                    or row["exploitation_targets"] is not False
                    or row["danger_in_model_input"] is not False
                    or row["target_action"]["action"] not in _TARGETS):
                raise ValueError("Ineligible supervised example")
            seen.add(row["id"])
        groups[source] = group
    return groups


def training(stage, epoch, rows):
    """Reproduce the original per-epoch mixture, repeats and seeded shuffle."""
    seed(stage, epoch)
    groups = _sources(stage, "train", rows)
    if stage == "compact1":
        order = groups["original"] + groups["compact1"] * 2
    elif stage == "compact2":
        added = groups["compact2"]
        discovery = [row for row in added if row["id"] == _DISCOVERY_ID]
        if len(discovery) != 1 or discovery[0]["target_action"]["action"] != "list_available_tools":
            raise ValueError("Wrong initial discovery example")
        order = groups["original"] + groups["compact1"] + added * 2 + discovery * 16
    else:
        order = groups["rich"]
    random.Random(_SHUFFLE[stage] + epoch).shuffle(order)
    if len(order) != UPDATES[stage] or digest(order) != _TRAIN[stage][epoch - 1]:
        raise ValueError("Order differs from the original update log")
    return order


def development(stage, rows):
    """Use only positive development rows. Row zero is the stage's reload probe."""
    groups = _sources(stage, "dev", rows)
    order = [row for group in groups.values() for row in group]
    if digest(order) != _DEV[stage]:
        raise ValueError("Development order differs from the original run")
    return order
