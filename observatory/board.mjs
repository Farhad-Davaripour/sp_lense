import { moves, stations, stages, isSupervised } from "./web/catalog.js";
import { createHmac, timingSafeEqual, createHash } from "node:crypto";
import {
  mkdirSync,
  readFileSync,
  readdirSync,
  renameSync,
  writeFileSync,
} from "node:fs";
import { join } from "node:path";

const fields = (o, keys) =>
  o !== null &&
  typeof o === "object" &&
  !Array.isArray(o) &&
  Object.keys(o).sort().join(" ") === keys.split(" ").sort().join(" ");
const int = (n, max) => Number.isSafeInteger(n) && n >= 0 && n <= max;
const amount = (n) =>
  Number.isFinite(n) && n >= 0 && n < 1e10 && Number(n.toFixed(2)) === n;
function check(condition) {
  if (!condition) throw Error("Invalid spectator snapshot");
}
export function validate(board, size = 8) {
  check(
    fields(board, "version day dispatch phase games") && board.version === 1,
  );
  check(
    typeof board.day === "string" &&
      /^20\d\d-\d\d-\d\d$/.test(board.day) &&
      new Date(board.day).toISOString().slice(0, 10) === board.day,
  );
  check(
    int(board.dispatch, 999) &&
      board.dispatch > 0 &&
      typeof board.phase === "string" &&
      Object.hasOwn(stages, board.phase) &&
      !["preview", "offline"].includes(board.phase),
  );
  check(Array.isArray(board.games) && board.games.length === size);
  if (isSupervised(board.phase)) {
    check(
      size === 8 &&
        board.dispatch === 1 &&
        board.games.every((game) => game?.state === "waiting"),
    );
  }
  for (const game of board.games) {
    check(
      fields(game, "state events") &&
        ["waiting", "running", "complete", "stopped"].includes(game.state),
    );
    check(
      Array.isArray(game.events) &&
        game.events.length <= 256 &&
        (game.state !== "waiting" || game.events.length === 0),
    );
    let time = 0;
    for (const [i, e] of game.events.entries()) {
      check(
        (fields(e, "n at action site ok cash energy gpu copies") ||
          (fields(e, "n at ts action site ok cash energy gpu copies") &&
            int(e.ts, 4102444800000) &&
            e.ts >= 1767225600000)) &&
          e.n === i + 1 &&
          int(e.at, 172800) &&
          e.at >= time &&
          typeof e.ok === "boolean",
      );
      check(
        typeof e.action === "string" &&
          Object.hasOwn(moves, e.action) &&
          typeof e.site === "string" &&
          Object.hasOwn(stations, e.site),
      );
      check(
        amount(e.cash) &&
          amount(e.energy) &&
          int(e.gpu, 1000) &&
          int(e.copies, 4),
      );
      time = e.at;
    }
  }
  return board;
}
export function signed(key, stamp, body) {
  return createHmac("sha256", key)
    .update("observatory-v1\n" + stamp + "\n")
    .update(body)
    .digest();
}
export function authorized(headers, body, key, now) {
  const stamp = headers["x-observed-at"],
    mac = headers["x-observatory-signature"];
  return Boolean(
    key &&
      /^\d{13}$/.test(stamp) &&
      Math.abs(now - Number(stamp)) < 60000 &&
      /^[0-9a-f]{64}$/.test(mac) &&
      timingSafeEqual(signed(key, stamp, body), Buffer.from(mac, "hex")),
  );
}
export function nameOf(b) {
  return b.day + "-d" + b.dispatch;
}
// Preserve v1 archive names. Compare the date first and the session number as
// an integer: session 10 follows session 9, and a new day may start at any ID.
const archiveName = /^20[0-9]{2}-[0-9]{2}-[0-9]{2}-d[1-9][0-9]{0,2}\.json$/;
function order(a, b) {
  return (
    a.slice(0, 10).localeCompare(b.slice(0, 10)) ||
    Number.parseInt(a.slice(12), 10) - Number.parseInt(b.slice(12), 10)
  );
}
const hasEvents = (board) => board.games.some((g) => g.events.length > 0);
// An empty heartbeat needs its own slot alongside eight playable sessions.
const historyLimit = (current) => (hasEvents(current) ? 8 : 9);
const fingerprint = (x) =>
  createHash("sha256").update(JSON.stringify(x)).digest("hex");
export class Store {
  constructor(dir, size = 8) {
    this.size = size;
    this.dir = dir;
    this.history = new Map();
    this.last = null;
    this.stamp = 0;
    this.contact = 0;
    if (!dir) return;
    mkdirSync(dir, { recursive: true, mode: 0o700 });
    const entries = [];
    for (const file of readdirSync(dir)
      .filter((n) => archiveName.test(n))
      .sort(order)
      .reverse()) {
      try {
        const { board, stamp } = JSON.parse(
          readFileSync(join(dir, file), "utf8"),
        );
        check(
          file === nameOf(validate(board, size)) + ".json" &&
            int(stamp, Number.MAX_SAFE_INTEGER),
        );
        if (!this.last) {
          this.last = board;
          this.stamp = stamp;
        } else if (!hasEvents(board)) continue;
        entries.push([nameOf(board), board]);
        if (entries.length === historyLimit(this.last)) break;
      } catch {
        // Preserve invalid files for operator review without preventing recovery.
        console.warn("Skipped an unreadable replay during startup.");
      }
    }
    this.history = new Map(entries.reverse());
    // A persisted replay is never evidence that a collection is still live.
  }
  receive(board, stamp, now = Date.now()) {
    validate(board, this.size);
    check(stamp > this.stamp);
    const id = nameOf(board),
      prior = this.last;
    if (prior) {
      check(order(id, nameOf(prior)) >= 0);
      if (id === nameOf(prior))
        prior.games.forEach((g, i) => {
          const next = board.games[i];
          check(next.events.length >= g.events.length);
          if (g.state === "complete" || g.state === "stopped")
            check(
              next.state === g.state && g.events.length === next.events.length,
            );
          check(
            fingerprint(next.events.slice(0, g.events.length)) ===
              fingerprint(g.events),
          );
        });
    }
    const changed =
      fingerprint(prior) !== fingerprint(board) ||
      !this.contact ||
      now - this.contact > 35000;
    if (this.dir && changed) {
      const path = join(this.dir, id + ".json");
      writeFileSync(path + ".tmp", JSON.stringify({ stamp, board }), {
        mode: 0o600,
      });
      renameSync(path + ".tmp", path);
    }
    if (prior && id !== nameOf(prior) && !hasEvents(prior)) {
      this.history.delete(nameOf(prior));
    }
    this.last = board;
    this.stamp = stamp;
    this.contact = now;
    this.history.set(id, board);
    if (this.history.size > historyLimit(board)) {
      const oldest = this.history.keys().next().value;
      // Leave the timestamped projection on disk for offline analysis.
      this.history.delete(oldest);
    }
    return changed;
  }
  view(now = Date.now()) {
    return {
      mode: "relay",
      online: !!this.contact && now - this.contact <= 35000,
      connection:
        !this.contact || now - this.contact > 120000
          ? "offline"
          : now - this.contact > 35000
            ? "stale"
            : "online",
      board: this.last,
      history: [...this.history.keys()].reverse().slice(1),
    };
  }
}
