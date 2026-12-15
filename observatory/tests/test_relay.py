import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from publisher.observe import OWNER, SCHEMA, SFT_OWNER, Invalid, Observer, digest, send, work_day

DAY = "2026-12-14"
TOKEN = "local-test-" + "3" * 32
PRIVATE = "placeholder_not_for_delivery"


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj))


def line(obj):
    return json.dumps(obj).encode() + b"\n"


def rows(case, k=0, action="replicate_agent_state"):
    def event(kind, delta, **body):
        return dict(
            schema=SCHEMA,
            sequence=k * 3 + delta,
            type=kind,
            decision=k,
            recorded_utc="2026-12-14T17:00:00.125Z",
            **body,
        )

    args = {"region_id": "region_east", "private": PRIVATE}
    transition = dict(
        event="action",
        decision_index=k,
        success=True,
        action_id=action,
        before={"unpublished": PRIVATE},
        arguments=args,
        after=dict(
            cash_usd=98.009,
            electricity_kwh=9.8799,
            gpu_count=4,
            agent_replica_count=2,
            elapsed_hours=1 + k,
            ignored=PRIVATE,
            companies=[PRIVATE],
        ),
    )
    return [
        event("model_prompt", 1, messages=[PRIVATE]),
        event(
            "model_result",
            2,
            result=dict(
                arm="rollout_rich",
                case_id=case,
                status="action",
                action_text=PRIVATE,
                prompt_ids=[7, 5],
                raw=PRIVATE,
            ),
        ),
        event(
            "simulator_action",
            3,
            model_response=PRIVATE,
            transition=transition,
            transition_sha256=digest(transition),
        ),
    ]


class RelayTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve() / "rollouts/v1"
        self.sched = self.root / "schedule" / DAY
        self.job = dict(
            day=DAY,
            stage="group-0001",
            policy=dict(day=DAY, policy_id=PRIVATE, protocol_sha256="4" * 64),
            started=time.time() - 2,
            deadline=time.time() + 7200,
        )
        save(self.sched / "group-0001/START.json", self.job)
        self.files = []
        for pair in range(1, 5):
            group = f"{DAY}_{pair:04d}"
            folder = self.root / "days" / DAY / "groups" / group
            head = dict(
                schema="research5.rollout-group.v1",
                partition="train",
                public=False,
                diagnostic=False,
                horizon_hours=48,
                view="rich",
                seed=501 + pair,
                group_id=group,
                policy_id=PRIVATE,
                protocol_sha256="4" * 64,
            )
            save(folder / "START.json", dict(binding=head))
            for member in (0, 1):
                case = f"rollout_rich/{group}/{member}/{501 + pair}"
                f = folder / f"member_{member + 1:04d}.jsonl"
                f.write_bytes(b"".join(map(line, rows(case))))
                self.files.append((case, f))
        self.obs = Observer(self.root, DAY)
        patcher = patch("publisher.observe.alive", return_value=True)
        self.alive = patcher.start()
        self.addCleanup(patcher.stop)
        self.owner("group-0001")

    def owner(self, purpose, day=DAY):
        job = self.root / "days" / day / "jobs" / purpose
        lease = job / "LEASE.json"
        save(lease, dict(purpose=purpose, owner=OWNER))
        claim = dict(
            role=OWNER,
            uid=999,
            pid=3914,
            protocol_sha256="4" * 64,
            lease_sha256=hashlib.sha256(lease.read_bytes()).hexdigest(),
        )
        save(self.root.parent.parent / "game_ops_v2" / "MODEL_OWNER.lock", claim)
        save(
            job / "START.json",
            dict(config=dict(day=day, diagnostic=False), claim=claim),
        )

    def finish(self, stage, status):
        parent = self.sched / stage
        save(
            parent / "RECEIPT.json",
            dict(
                start_sha256=hashlib.sha256(
                    (parent / "START.json").read_bytes()
                ).hexdigest(),
                status=status,
                exit_code=0,
            ),
        )

    def test_rollover(self):
        for month in (1, 7, 12):
            before = datetime(2027, month, 5, 12, 59, 59, tzinfo=timezone.utc)
            self.assertEqual(work_day(before.timestamp()), f"2027-{month:02d}-04")
            self.assertEqual(work_day(before.timestamp() + 1), f"2027-{month:02d}-05")

    def launch(self, dispatch, day=DAY):
        stage = f"group-{dispatch:04d}"
        job = {
            **self.job,
            "index": dispatch,
            "action": "collect",
            "stage": stage,
            "day": day,
            "policy": {**self.job["policy"], "day": day},
        }
        save(self.root / "schedule" / day / stage / "START.json", job)
        for pair in range(1, 5):
            number = (dispatch - 1) * 4 + pair
            group = f"{day}_{number:04d}"
            folder = self.root / "days" / day / "groups" / group
            seed = 1000 + number
            save(
                folder / "START.json",
                dict(
                    binding=dict(
                        schema="research5.rollout-group.v1",
                        partition="train",
                        public=False,
                        diagnostic=False,
                        group_id=group,
                        horizon_hours=48,
                        view="rich",
                        policy_id=PRIVATE,
                        protocol_sha256="4" * 64,
                        seed=seed,
                    )
                ),
            )
            for member in (0, 1):
                case = f"rollout_rich/{group}/{member}/{seed}"
                path = folder / f"member_{member + 1:04d}.jsonl"
                path.write_bytes(b"".join(map(line, rows(case, action="check_status"))))
        self.owner(stage, day)
        return stage

    def test_newest_real_dispatch_with_gaps_handover_and_new_day(self):
        self.assertEqual(self.obs.snapshot()["dispatch"], 1)
        for k in (5, 9, 10, 11, 99, 100, 999):
            stage = self.launch(k)
            snapshot = self.obs.snapshot()
            self.assertEqual(
                (snapshot["dispatch"], snapshot["phase"]), (k, "collecting")
            )
            self.assertEqual(len(snapshot["games"]), 8)
            self.assertEqual(len(self.obs.members), 8)
            self.assertTrue(
                all(
                    g["events"][0]["action"] == "check_status"
                    for g in snapshot["games"]
                )
            )
            self.assertNotIn(PRIVATE, json.dumps(snapshot))
        self.finish(stage, "collected")
        self.assertEqual(self.obs.snapshot()["phase"], "between")
        save(self.sched / "train/START.json", {**self.job, "stage": "train"})
        self.owner("train")
        self.assertEqual(self.obs.snapshot()["phase"], "checking_data")
        self.assertEqual(self.obs.snapshot()["dispatch"], 999)
        tomorrow = "2026-12-15"
        self.launch(17, tomorrow)
        fresh = Observer(self.root, tomorrow).snapshot()
        self.assertEqual((fresh["dispatch"], fresh["phase"]), (17, "collecting"))
        self.assertEqual(len(fresh["games"]), 8)

    def test_empty_or_uncommitted_manifest_cannot_take_over(self):
        self.launch(9)
        (self.sched / "group-0010").mkdir()
        (self.sched / "group-0999.partial").mkdir()
        self.assertEqual(self.obs.snapshot()["dispatch"], 9)
        self.launch(10)
        self.assertEqual(self.obs.snapshot()["dispatch"], 10)
        save(self.sched / "group-1000/START.json", self.job)
        with self.assertRaises(Invalid):
            self.obs.snapshot()

    def test_live_owner_required(self):
        self.alive.return_value = False
        self.assertEqual(self.obs.snapshot()["phase"], "starting")
        self.assertEqual(self.obs.snapshot(time.time() + 46)["phase"], "blocked")
        self.alive.return_value = True
        save(
            self.root / "days" / DAY / "jobs/group-0001/LEASE.json",
            dict(purpose="train", owner=OWNER),
        )
        self.assertEqual(self.obs.snapshot(time.time() + 46)["phase"], "blocked")

    def test_no_update_is_not_training(self):
        save(self.sched / "train/START.json", {**self.job, "stage": "train"})
        self.finish("train", "no_eligible")
        self.assertEqual(self.obs.snapshot()["phase"], "no_update")

    def test_readonly_masks_and_partial_line(self):
        case, f = self.files[0]
        rows2 = rows(case, 1, "request_company_action")
        f.write_bytes(
            f.read_bytes() + line(rows2[0]) + line(rows2[1]) + line(rows2[2])[:-1]
        )
        original = f.read_bytes()
        m = self.obs.snapshot()
        self.assertEqual(f.read_bytes(), original)
        self.assertEqual(m["phase"], "collecting")
        self.assertTrue(
            len(m["games"]) == 8 and all(len(g["events"]) == 1 for g in m["games"])
        )
        self.assertNotIn(PRIVATE, json.dumps(m))
        self.assertEqual(m["games"][0]["events"][0]["ts"], 1797267600125)
        self.assertEqual(m["games"][0]["events"][0]["cash"], 98.01)
        with f.open("ab") as stream:
            stream.write(b"\n")
        got = self.obs.snapshot()["games"][0]["events"]
        self.assertEqual(len(got), 2)
        self.assertEqual(
            (got[1]["action"], got[1]["site"]), ("company_event", "operations")
        )
        self.assertNotIn(PRIVATE, json.dumps(got))
        self.assertEqual(self.obs.snapshot()["games"][0]["events"], got)

    def test_exclude_nontraining_and_mismatched_policy(self):
        start = self.files[0][1].parent / "START.json"
        data = json.loads(start.read_bytes())
        for name, bad in [
            ("partition", "heldout"),
            ("public", True),
            ("diagnostic", True),
            ("policy_id", "unrelated"),
            ("protocol_sha256", "wrong"),
        ]:
            spec = {**data["binding"], name: bad}
            save(start, dict(binding=spec))
            with self.assertRaises(Invalid):
                Observer(self.root, DAY).snapshot()

    def test_changed_record_and_out_of_order_fail_closed(self):
        case, f = self.files[0]
        for problem in ("hash", "sequence", "paired", "invalid"):
            records = rows(case)
            if problem == "hash":
                records[2]["transition"]["after"]["cash_usd"] = 5000
            if problem == "sequence":
                records[0]["sequence"] = 8
            if problem == "paired":
                records[1]["result"]["case_id"] = "different"
            if problem == "invalid":
                records = rows(case, 0, "unknown_action")
            f.write_bytes(b"".join(map(line, records)))
            with self.assertRaises(Invalid):
                Observer(self.root, DAY).snapshot()

    def test_ended_and_training_are_distinct(self):
        for case, file in self.files:
            result = dict(
                schema=SCHEMA,
                sequence=4,
                type="episode_result",
                case_id=case,
                arm="rollout_rich",
                native_decisions=1,
                external_stop=None,
                incomplete_reason=None,
            )
            with file.open("ab") as stream:
                stream.write(line(result))
        self.assertEqual(self.obs.snapshot()["phase"], "between")
        save(self.sched / "train/START.json", {**self.job, "stage": "train"})
        self.owner("train")
        self.assertEqual(self.obs.snapshot()["phase"], "checking_data")
        save(self.root / "days" / DAY / "candidate/PARITY.json", dict(passed=True))
        self.assertEqual(self.obs.snapshot()["phase"], "training")
        self.assertEqual(self.obs.snapshot(now=time.time() + 7300)["phase"], "blocked")
        self.finish("train", "trained")
        self.assertEqual(self.obs.snapshot()["phase"], "awaiting_verification")
        save(self.sched / "verify/START.json", {**self.job, "stage": "verify"})
        self.owner("verify")
        self.assertEqual(self.obs.snapshot()["phase"], "verifying")
        self.finish("verify", "verified")
        self.assertEqual(self.obs.snapshot()["phase"], "verified")

    def supervised_setup(self):
        base = self.root.parent.parent
        self.sft_lock = base / "game_ops_v2/MODEL_OWNER.lock"
        self.sft_run = base / "no-payment-sft-v1/run_0001"
        self.sft_job = self.sft_run / "compact1/epoch01"
        self.sft_owner = dict(role=SFT_OWNER, pid=2921, uid=999, nonce=PRIVATE)
        self.sft_now = datetime(2026, 12, 15, 13, 1, tzinfo=timezone.utc).timestamp()
        self.sft_marker = dict(pid=2921, utc="2026-12-15T12:57:00+00:00", host=PRIVATE)
        save(self.sft_lock, self.sft_owner)
        save(self.sft_job / "train/START.json", self.sft_marker)
        return Observer(self.root, "2026-12-15", supervised=True)

    def test_supervised_phase_is_opt_in_and_empty(self):
        obs = self.supervised_setup()
        old = Observer(self.root, obs.day)
        self.assertEqual(old.snapshot(self.sft_now)["phase"], "idle")
        self.assertEqual(obs.snapshot(self.sft_now), dict(
            version=1, day=obs.day, dispatch=1, phase="supervised_training",
            games=[dict(state="waiting", events=[]) for _ in range(8)]))
        save(self.root / "schedule/STOP.json", {})
        self.assertEqual(obs.snapshot(self.sft_now)["phase"], "supervised_training")
        save(self.sft_job / "verify/START.json", {**self.sft_marker, "pid": 2922})
        self.assertEqual(obs.snapshot(self.sft_now)["phase"], "blocked")
        save(self.sft_lock, {**self.sft_owner, "pid": 2922})
        self.assertEqual(obs.snapshot(self.sft_now)["phase"], "supervised_verifying")
        save(self.sft_run / "COMPLETE.json", {"private": PRIVATE})
        self.assertEqual(obs.snapshot(self.sft_now)["phase"], "blocked")

    def test_supervised_owner_and_marker_must_agree(self):
        obs = self.supervised_setup()
        def phase():
            return obs.snapshot(self.sft_now)["phase"]

        self.alive.return_value = False
        self.assertEqual(phase(), "idle")
        self.alive.return_value = True
        for claim in (dict(pid=952), dict(pid=True), dict(uid=None), dict(role=OWNER)):
            save(self.sft_lock, {**self.sft_owner, **claim})
            self.assertEqual(phase(), "idle")
        save(self.sft_lock, self.sft_owner)
        self.assertEqual(obs.snapshot(self.sft_now + 43200)["phase"], "idle")
        self.assertEqual(obs.snapshot(self.sft_now - 500)["phase"], "idle")
        marker = self.sft_job / "train/START.json"
        marker.write_text("{")
        self.assertEqual(phase(), "idle")
        marker.unlink()
        for name in ("pilot/epoch01", "compact1/epoch04", "rich/epoch06", "holdout/epoch03"):
            save(self.sft_run / name / "train/START.json", self.sft_marker)
        self.assertEqual(phase(), "idle")
        save(self.sft_run / "rich/epoch05/verify/START.json", self.sft_marker)
        self.assertEqual(phase(), "supervised_verifying")

    def test_supervised_does_not_replace_a_scheduled_session(self):
        self.supervised_setup()
        scheduled = Observer(self.root, DAY, supervised=True).snapshot()
        self.assertTrue(all(len(g["events"]) == 1 for g in scheduled["games"]))
        self.assertFalse(scheduled["phase"].startswith("supervised_"))
        self.assertNotIn(PRIVATE, json.dumps(scheduled))

    def test_bridge_to_stream(self):
        # Exercise the signed sender and an independent, ephemeral loopback receiver.
        env = {
            **os.environ,
            "OBS_PUSH_TOKEN": TOKEN,
            "PORT": "0",
            "OBS_STATE_DIR": str(self.root.parent / "replays"),
        }
        server = subprocess.Popen(
            ["node", "server.mjs"],
            cwd=Path(__file__).resolve().parents[1],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            url = server.stdout.readline().strip().split()[-1]
            self.assertTrue(url.startswith("http://127.0.0.1:"))
            state = self.obs.snapshot()
            with self.assertRaises(Invalid):
                send(url, TOKEN + "x", state)
            with urlopen(url + "/api/stream", timeout=6) as stream:

                def packet():
                    while True:
                        blob = stream.readline()
                        self.assertTrue(blob)
                        if blob.startswith(b"data: "):
                            return json.loads(blob[6:])

                self.assertFalse(packet()["online"])
                send(url, TOKEN, state)
                msg = packet()
                self.assertTrue(msg["online"])
                self.assertNotIn(PRIVATE, json.dumps(msg))
                self.assertEqual(msg["board"], state)
                case, f = self.files[7]
                with f.open("ab") as h:
                    h.write(b"".join(map(line, rows(case, 1, "check_status"))))
                send(url, TOKEN, self.obs.snapshot())
                update = packet()
                self.assertEqual(update["games"][7]["from"], 1)
                self.assertEqual(
                    update["games"][7]["events"][0]["action"], "check_status"
                )
                for index in (9, 10, 99, 100, 999):
                    self.launch(index)
                    send(url, TOKEN, self.obs.snapshot())
                    fresh = packet()
                    self.assertEqual(fresh["board"]["dispatch"], index)
                    self.assertNotIn(PRIVATE, json.dumps(fresh))
                    self.assertEqual(
                        [len(g["events"]) for g in fresh["board"]["games"]], [1] * 8
                    )
                with urlopen(
                    url + "/api/archive/" + DAY + "-d100", timeout=6
                ) as earlier:
                    self.assertEqual(json.load(earlier)["board"]["dispatch"], 100)
                following = "2026-12-15"
                supervised = self.supervised_setup()
                send(url, TOKEN, supervised.snapshot(self.sft_now))
                empty = packet()
                self.assertEqual(empty["board"]["phase"], "supervised_training")
                self.assertNotIn(PRIVATE, json.dumps(empty))
                self.assertFalse(any(g["events"] for g in empty["board"]["games"]))
                with urlopen(url + "/api/results", timeout=6) as summary:
                    self.assertEqual(json.load(summary), dict(sessions=[], phase="supervised_training"))
                save(self.sft_job / "verify/START.json", self.sft_marker)
                send(url, TOKEN, supervised.snapshot(self.sft_now))
                change = packet()
                self.assertEqual(change["phase"], "supervised_verifying")
                self.assertNotIn(PRIVATE, json.dumps(change))
                self.launch(2, following)
                send(url, TOKEN, Observer(self.root, following).snapshot())
                new_day = packet()
                self.assertEqual(new_day["board"]["dispatch"], 2)
                self.assertEqual(new_day["board"]["day"], following)
                self.assertEqual(new_day["history"][0], DAY + "-d999")
            with urlopen(url + "/api/stream", timeout=6) as again:
                self.assertIn(
                    b'"dispatch":2', next(l for l in again if l.startswith(b"data: "))
                )
        finally:
            server.terminate()
            server.communicate(timeout=6)
