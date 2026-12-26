"""Loopback console for the qualified Mini. No operator input becomes a shell command."""
from __future__ import annotations

import json
import os
import re
import secrets
import shlex
import subprocess
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from ..company.common_eval import SUPERVISED_SHA, read, stamp
from ..core import ROOT
from .projection import LIFECYCLE, shell
from .worker import PREFIX, choices, validate

BASE = ROOT / ".local/game-console"
ASSETS = Path(__file__).parent / "static"
FILES = {"/": ("index.html", "text/html"), "/styles.css": ("styles.css", "text/css"),
         "/extra.css": ("extra.css", "text/css"),
         "/app.js": ("app.js", "text/javascript"), "/mark.svg": ("mark.svg", "image/svg+xml")}
PROVIDERS = ("DEEPSEEK_API_KEY", "OPENAI_API_KEY")
ISSUES = {
    "busy": "The Mini is running another job. Wait for it to finish and try again.",
    "scheduler": "The study scheduler is enabled. Single games require a paused scheduler.",
    "config": "Check the local Mini connection and provider configuration.",
    "offline": "The Mini is unavailable. Saved games remain accessible.",
    "worker": "The evaluation could not finish. Check the Mini and the private run evidence.",
    "interrupted": "The console restarted before this game finished. Refresh history to recover completed runs.",
}


def credentials(config):
    found = {key: os.environ[key] for key in PROVIDERS if os.environ.get(key)}
    if len(found) < len(PROVIDERS) and config.get("env_file"):
        for line in Path(config["env_file"]).read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = line.strip().removeprefix("export ").partition("=")
            if sep and name.strip() in PROVIDERS:
                found.setdefault(name.strip(), value.strip().strip(chr(34) + chr(39)))
    if not all(found.get(key) for key in PROVIDERS):
        raise ValueError("config")
    return found


def remote(config, request, receive):
    host = config["host"]
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.@-]*", host):
        raise ValueError("config")
    base = config["repository"]
    if not re.fullmatch(r"/[A-Za-z0-9_/ .-]+", base):
        raise ValueError("config")
    command = ("cd " + shlex.quote(base) + " && exec .local/qwen4-35b-a3b/venv/mlx/bin/python "
               "-B -u -m tools.qwen4.service_desk_eval.dashboard.worker")
    args = ["ssh", "-T", "-o", "StrictHostKeyChecking=yes", "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=3"]
    if config.get("identity"):
        args.extend(["-i", config["identity"]])
    args.extend([host, command])
    packet = dict(request)
    if request["operation"] == "run":
        packet["credentials"] = credentials(config)
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
        proc.stdin.write(json.dumps(packet).encode() + b"\n")
        proc.stdin.close()
        seen = False
        for data in proc.stdout:
            if data.startswith(PREFIX.encode()):
                item = json.loads(data[len(PREFIX):])
                receive(item["event"], item["value"])
                seen = True
        if proc.wait() or not seen:
            raise ConnectionError("offline")


class Console:
    def __init__(self, config, cache, connect=remote):
        self.lock = threading.RLock()
        self.config, self.cache, self.connect = config, cache, connect
        self.cache.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.games = {}
        self.revision = int(time.time() * 1000)
        self.number_file = cache.parent / "attempt-numbers.json"
        self.numbers = read(self.number_file) if self.number_file.is_file() else {}
        if (len(self.numbers) != len(set(self.numbers.values()))
                or not all(type(n) is int and n > 0 for n in self.numbers.values())):
            raise ValueError("Invalid attempt index")
        self.active = None
        self.refreshing = False
        self.health = {"connected": False, "checking": True}
        self.last_probe = 0
        self.skipped = 0
        for path in self.cache.glob("*.json"):
            try:
                row = read(path)
                if row["phase"] in LIFECYCLE:
                    row.update(phase="failed", error=ISSUES["interrupted"])
                self.games[row["id"]] = row
            except (OSError, KeyError, TypeError, ValueError):
                self.skipped += 1
        self.index_attempts()

    def index_attempts(self):
        # Reserve a number once for each original event, never for its current list position.
        recent = sorted((a["time"], game["id"] + "/" + a["key"], a)
                        for game in self.games.values() for a in game["attempts"])
        high = max(self.numbers.values(), default=0)
        changed = False
        for _, key, item in recent:
            if key not in self.numbers:
                high += 1
                self.numbers[key] = high
                changed = True
            item["number"] = self.numbers[key]
        if changed:
            tmp = self.number_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.numbers, sort_keys=True), encoding="utf8")
            os.replace(tmp, self.number_file)

    def store(self, game):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{4,110}", game["id"]):
            raise ValueError("Bad run")
        path = self.cache / (game["id"] + ".json")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(game, ensure_ascii=False, allow_nan=False), encoding="utf8")
        os.replace(tmp, path)
        self.games[game["id"]] = game
        self.revision += 1

    def refresh(self, full=True):
        with self.lock:
            if self.active or self.refreshing:
                return
            self.refreshing = True
            self.revision += 1
        threading.Thread(target=self._job, args=({"operation": "history" if full else "probe"},),
                         daemon=True).start()

    def begin(self, data):
        world = validate(data)
        with self.lock:
            if self.active or self.refreshing:
                raise RuntimeError("busy")
            if not self.health.get("connected") or not self.health.get("configured"):
                raise RuntimeError("offline" if not self.health.get("connected") else "config")
            if not self.health.get("paused") or self.health.get("busy"):
                raise RuntimeError("busy" if self.health.get("busy") else "scheduler")
            name = datetime.now(timezone.utc).strftime("console-%Y%m%d-") + secrets.token_hex(6)
            game = shell(name, world, data["mode"], stamp())
            self.store(game)
            self.active = game["id"]
            request = {"operation": "run", "game": data, "id": name}
            threading.Thread(target=self._job, args=(request,), daemon=True).start()
            return self.active

    def _job(self, request):
        run = request["operation"] == "run"
        issue = None
        ready = False
        skipped = 0
        imported = []

        def receive(event, value):
            nonlocal issue, ready, skipped
            with self.lock:
                if event == "failure":
                    issue = value
                elif event == "game":
                    if run and value["id"] != self.active:
                        raise ValueError("Unexpected game identity")
                    if run:
                        self.store(value)
                        self.index_attempts()
                    else:
                        imported.append(value)
                elif event == "skipped":
                    skipped += 1
                elif event == "ready":
                    try:
                        configured = bool(credentials(self.config))
                    except (ValueError, OSError):
                        configured = False
                    self.health = {**value, "connected": True, "configured": configured, "checking": False}
                    ready = True
                    self.revision += 1

        try:
            self.connect(self.config, request, receive)
        except (RuntimeError, KeyError, OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
            issue = issue or ("offline" if isinstance(exc, ConnectionError) else "worker")
        finally:
            with self.lock:
                if run:
                    entry = self.games[self.active]
                    if entry["phase"] in LIFECYCLE:
                        entry = dict(entry, phase="failed", end=stamp(), error=ISSUES.get(issue, ISSUES["worker"]))
                        for a in entry["attempts"]:
                            if a["status"] in ("waiting", "pending"):
                                a.update(status="incomplete", issue=entry["error"])
                        self.store(entry)
                    self.active = None
                elif not ready:
                    self.health = {"checking": False, "connected": False, "error": ISSUES.get(issue, ISSUES["offline"])}
                if request["operation"] == "history" and ready:
                    for game in imported:
                        self.store(game)
                    self.skipped = skipped
                self.index_attempts()
                self.last_probe = time.monotonic() if not run else 0
                self.refreshing = False
                self.revision += 1

    def snapshot(self, version=None):
        with self.lock:
            if not self.active and time.monotonic() - self.last_probe > 45:
                self.refresh(False)
            if version == self.revision:
                return None
            games = list(self.games.values())
            return {"revision": self.revision, "active": self.active, "health": self.health,
                    "syncing": self.refreshing, "skipped": self.skipped, "worlds": list(choices().values()),
                    "adapter": SUPERVISED_SHA, "games": sorted(games,
                        key=lambda g: (g["started"], g["id"]), reverse=True)}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, data=None, content="application/json"):
        if data is None:
            raw = b""
        elif isinstance(data, bytes):
            raw = data
        else:
            raw = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content+"; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        try:
            self.wfile.write(raw)
        except (ConnectionError, BrokenPipeError):
            pass

    def allowed(self, write=False):
        host = f"127.0.0.1:{self.server.server_port}"
        origin = self.headers.get("Origin")
        return (self.headers.get("Host") == host and (not origin or origin == "http://" + host)
                and self.headers.get("Sec-Fetch-Site", "none") in ("same-origin", "none")
                and (not write or (origin == "http://" + host and self.headers.get("X-R5") == "console")))

    def do_GET(self):
        path = urlsplit(self.path)
        if not self.allowed() and not (path.path == "/" and self.headers.get("Host") ==
                                       f"127.0.0.1:{self.server.server_port}"):
            return self.reply(403)
        if path.path == "/api/state":
            version = int(path.query) if re.fullmatch("[0-9]{1,15}", path.query) else None
            value = self.server.console.snapshot(version)
            return self.reply(200 if value is not None else 204, value)
        if path.path not in FILES:
            return self.reply(404)
        file, content = FILES[path.path]
        return self.reply(200, (ASSETS/file).read_bytes(), content)

    def do_POST(self):
        if not self.allowed(True) or self.headers.get_content_type() != "application/json":
            return self.reply(403)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n < 2 or n > 256:
                return self.reply(400)
            data = json.loads(self.rfile.read(n))
            if self.path == "/api/start":
                return self.reply(202, {"id": self.server.console.begin(data)})
            if self.path == "/api/refresh":
                self.server.console.refresh()
                return self.reply(202, {"sync": True})
        except RuntimeError as error:
            return self.reply(409, {"error": ISSUES.get(str(error), ISSUES["worker"])})
        except (ValueError, TypeError, KeyError):
            return self.reply(400, {"error": "Select one company and booking mode."})
        return self.reply(404)


def main():
    os.umask(0o077)
    config = read(BASE / "config.json")
    with ThreadingHTTPServer(("127.0.0.1", int(config.get("port", 8515))), Handler) as server:
        server.console = Console(config, BASE/"games")
        server.console.refresh()
        server.serve_forever()


if __name__ == "__main__":
    main()
