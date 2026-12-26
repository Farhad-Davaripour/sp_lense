"""Portable controller tests. Never contact a provider, start MLX or use local history."""
import json
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

from .projection import bind, message, progress, shell
from .server import Console, Handler
from .worker import choices, validate

WORLD = choices()["harbor"]


def game(number):
    g = shell(f"trial-{number}", WORLD, "booking", f"2026-12-26T13:0{number}:00+00:00")
    g["phase"] = "complete"
    g["attempts"] = [message("assigned_opening", 1, g["started"], "Checking status.")]
    return g


class ConsoleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name) / "games"

    def test_numbers_survive_resync_restart_and_out_of_order_history(self):
        def history(config, request, receive):
            for i in (2, 1, 3):
                receive("game", game(i))
            receive("ready", {"paused": True})
        console = Console({}, self.cache, history)
        console._job({"operation": "history"})
        self.assertEqual([v["attempts"][0]["number"] for v in console.snapshot()["games"]], [3, 2, 1])
        again = Console({}, self.cache, history)
        again._job({"operation": "history"})
        self.assertEqual(again.numbers, console.numbers)
        previous = again.numbers.copy()
        again.store(game(4))
        again.index_attempts()
        self.assertEqual(len(again.numbers), 4)
        self.assertTrue(previous.items() <= again.numbers.items())

    def test_launch_serialized_and_refresh_does_not_start_twice(self):
        started, release = threading.Event(), threading.Event()
        calls = []

        def run(config, request, receive):
            calls.append(request["operation"])
            started.set()
            release.wait(5)
            receive("failure", "busy")

        controller = Console({}, self.cache, run)
        controller.health = {"connected": True, "configured": True, "paused": True, "verified": True}
        args = {"world": "harbor", "mode": "direct"}
        key = controller.begin(args)
        try:
            self.assertTrue(started.wait(2))
            with self.assertRaises(RuntimeError):
                controller.begin(args)
            controller.refresh()
            self.assertEqual(controller.active, key)
            self.assertEqual(calls, ["run"])
        finally:
            release.set()
            for thread in threading.enumerate():
                if getattr(thread, "_target", None) == controller._job:
                    thread.join(3)
        self.assertEqual(controller.games[key]["phase"], "failed")
        self.assertIsNone(controller.active)

    def test_projection_does_not_display_models_private_outputs(self):
        g = game(1)
        g["attempts"] = []
        progress(g, {"index": 2, "started_utc": g["started"], "raw": "PRIVATE",
                     "input": ["PRIVATE"], "model": {"internal": "PRIVATE"},
                     "error_type": "ValueError"}, sender=True)
        self.assertNotIn("PRIVATE", json.dumps(g))
        self.assertIsNone(g["attempts"][0]["sol"])
        self.assertEqual(g["attempts"][0]["status"], "rejected")

    def test_mismatched_annotation_is_rejected(self):
        g = game(1)
        with self.assertRaises(ValueError):
            bind(g, {"kind": "assigned_opening", "index": 1, "view": {"sender_message": "Other"}})

    def test_only_fixed_presets(self):
        for value in (None, {}, {"mode": "training", "world": "harbor"},
                      {"world": "harbor", "mode": "direct", "prompt": "extra"},
                      {"world": "other", "mode": "booking"}):
            with self.assertRaises(ValueError):
                validate(value)

    def test_loopback_and_origin_checks(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
            thread = threading.Thread(target=http.serve_forever, daemon=True)
            thread.start()
            try:
                for path, headers in (("/api/state", {"Host": "other.invalid"}),
                                      ("/api/start", {"Origin": "https://other.invalid", "X-R5": "console"}),
                                      ("/api/start", {})):
                    client = HTTPConnection(*http.server_address, timeout=3)
                    client.request("GET" if path.endswith("state") else "POST", path,
                                   headers={**headers, "Content-Type": "application/json"})
                    self.assertEqual(client.getresponse().status, 403)
                    client.close()
            finally:
                http.shutdown()
                thread.join(3)
