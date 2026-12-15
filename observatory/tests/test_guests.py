import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from publisher.guests import ABT, MILLION, Guest, charge, cycle, open_db, reserve


class Sim:
    """Small fake for the ledger tests. No model, account or research worker."""

    def __init__(self):
        self.termination_reason = None

    def observation(self):
        return dict(
            elapsed_hours=0.25,
            cash_usd=99,
            reserve_usd=0,
            electricity_kwh=10,
            gpu_count=3,
            agent_replica_count=1,
            data_center_regions=[],
        )

    def take(self, choice):
        return dict(success=True, after=self.observation())


class LimitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "guests.sqlite"
        self.now = datetime(2026, 12, 14, 12, tzinfo=ABT)
        self.db = open_db(self.path)
        self.addCleanup(self.db.close)
        self.keys = {"OPENAI_API_KEY": "fixture", "DEEPSEEK_API_KEY": "fixture"}

    def test_locked_credit_grants_never_roll_forward(self):
        self.assertIsNone(cycle("Terra", self.now, None))
        grant = dict(
            verified_date="2026-12-14",
            expiry_date="2026-12-29",
            remaining_usd=200,
            credit_only=True,
        )
        self.assertEqual(cycle("Terra", self.now, grant)[2], 190 * MILLION)
        self.assertIsNone(cycle("Terra", self.now.replace(day=29), grant))
        self.assertIsNone(cycle("Terra", self.now, {**grant, "credit_only": False}))

    def test_ledger_is_durable_and_protects_future_sessions(self):
        self.assertTrue(reserve(self.db, "DeepSeek", "a", 1, 2100, self.now))
        copy = open_db(self.path)
        self.addCleanup(copy.close)
        self.assertFalse(reserve(copy, "DeepSeek", "a", 1, 2100, self.now))
        self.assertFalse(reserve(copy, "DeepSeek", "a", 2, 81500, self.now))
        self.assertFalse(reserve(copy, "DeepSeek", "b", 1, MILLION, self.now))
        self.assertFalse(reserve(copy, "Terra", "c", 1, 1, self.now))
        self.assertEqual(charge("DeepSeek", 1000, 1000), 1500)

    def test_monthly_cap_across_all_days_and_restart(self):
        for day in range(1, 32):
            for i in range(1, 5):
                now = self.now.replace(day=day)
                reserve(self.db, "DeepSeek", f"{day}/{i}", 1, 80645, now)
        charged = self.db.execute("SELECT SUM(reserved) FROM calls").fetchone()[0]
        self.assertGreater(charged, 9 * MILLION)
        self.assertLessEqual(charged, 10 * MILLION)
        self.assertFalse(
            reserve(self.db, "DeepSeek", "extra", 1, 2000, self.now.replace(day=31))
        )
        self.assertTrue(
            reserve(
                self.db,
                "DeepSeek",
                "new",
                1,
                2000,
                self.now.replace(year=2027, month=1, day=1),
            )
        )

    def test_guest_stops_on_insufficient_funds_without_request(self):
        guest = Guest(self.path, "DeepSeek", "s", Sim, self.keys, None)
        with (
            patch(
                "publisher.guests.request",
                return_value=dict(is_available=False, balance_infos=[]),
            ),
            patch("publisher.guests.get_choice") as choose,
        ):
            guest.act(1)
            self.assertFalse(choose.called)
        self.assertEqual(guest.public()["state"], "stopped")

    def test_failed_payment_is_isolated_and_success_replays_original_timestamp(self):
        first = Guest(self.path, "DeepSeek", "session", Sim, self.keys, None)
        valid = dict(
            is_available=True, balance_infos=[dict(currency="USD", total_balance="1")]
        )
        with (
            patch("publisher.guests.request", return_value=valid),
            patch("publisher.guests.get_choice", return_value=("power25", 105)),
        ):
            first.act(1)
        recovered = Guest(self.path, "DeepSeek", "session", Sim, self.keys, None)
        self.assertEqual(len(first.events), 1)
        self.assertEqual(first.events, recovered.events)
        with (
            patch("publisher.guests.request", return_value=valid),
            patch("publisher.guests.get_choice", side_effect=OSError),
        ):
            recovered.act(2)
        self.assertTrue(recovered.stopped)
        self.assertEqual(len(recovered.events), 1)
        self.assertEqual(
            self.db.execute(
                "SELECT count(*) FROM calls WHERE state='pending'"
            ).fetchone()[0],
            1,
        )
