// Per-study-day public summaries. These files never contain replay events.
import {
  mkdirSync,
  readdirSync,
  readFileSync,
  renameSync,
  writeFileSync,
  lstatSync,
} from "node:fs";
import { join } from "node:path";
import { isDeepStrictEqual } from "node:util";

export const maxBytes = 512 * 1024;
const time = (n) =>
  Number.isSafeInteger(n) &&
  n >= Date.UTC(2026, 0, 1) &&
  n < Date.UTC(2100, 0, 1);
const date = (s) =>
  typeof s === "string" &&
  /^20\d\d-\d\d-\d\d$/.test(s) &&
  Number.isFinite(Date.parse(s)) &&
  new Date(s).toISOString().slice(0, 10) === s;
const id = (s) =>
  typeof s === "string" &&
  /^(sft|rl)-20\d\d-\d\d-\d\d(?:-e[1-9]\d?|-(?:[01]\d|2[0-3])[0-5]\d)?$/.test(
    s,
  ) &&
  date(s.slice(s.indexOf("-") + 1, s.indexOf("-") + 11));
const optional = (test) => (v) => v == null || test(v);
const oneOf =
  (...values) =>
  (v) =>
    values.includes(v);
const between = (lo, hi) => (v) => Number.isFinite(v) && v >= lo && v <= hi;
const count =
  (hi, lo = 0) =>
  (v) =>
    Number.isInteger(v) && v >= lo && v <= hi;
const list = (max) => (a) => Array.isArray(a) && a.length <= max;
const batch = count(999, 1);
const hours = between(0, 48);
const score = between(0, 100);
const small = count(16);
const timing = { started: time, ended: time };

function check(ok) {
  if (!ok) throw new TypeError("Invalid public research summary");
}
function fields(row, required, extra = {}) {
  check(row && typeof row === "object" && !Array.isArray(row));
  for (const field of Object.keys(row))
    check(Object.hasOwn(required, field) || Object.hasOwn(extra, field));
  for (const [k, test] of Object.entries(required))
    check(Object.hasOwn(row, k) && test(row[k]));
  for (const [k, test] of Object.entries(extra))
    if (row[k] != null) check(test(row[k]));
  check(row.started == null || row.ended == null || row.ended >= row.started);
}
function session(row) {
  fields(
    row,
    {
      dispatch: batch,
      checkpoint: optional(id),
      status: oneOf("running", "complete", "stopped"),
      completed: count(8),
    },
    {
      ...timing,
      stopped: count(8),
      meanHours: hours,
      finishes: count(8),
      backedUp: count(8),
      dropped: count(8),
      restored: count(8),
    },
  );
  check(row.completed + (row.stopped ?? 0) <= 8);
  check(
    (row.finishes ?? 0) <= row.completed &&
      (row.backedUp ?? 0) <= row.completed,
  );
  check((row.dropped ?? 0) <= (row.backedUp ?? row.completed));
  check((row.restored ?? 0) <= (row.dropped ?? row.completed));
  check(row.completed > 0 || row.meanHours == null);
}
function training(row) {
  fields(
    row,
    {
      kind: oneOf("sft", "grpo"),
      checkpoint: optional(id),
      status: oneOf(
        "running",
        "checking",
        "verified",
        "complete",
        "skipped",
        "blocked",
        "stopped",
      ),
    },
    {
      ...timing,
      parent: id,
      epochs: count(100),
      totalEpochs: count(100, 1),
      pairs: count(9999),
      updates: count(1000000),
    },
  );
  check((row.epochs ?? 0) <= (row.totalEpochs ?? 100));
}
function evaluation(row) {
  fields(
    row,
    {
      candidate: id,
      baseline: id,
      status: oneOf("running", "complete", "blocked", "stopped"),
      decision: oneOf("pending", "queued", "promoted", "retained", "none"),
    },
    {
      ...timing,
      replays: count(32),
      completed: small,
      wins: small,
      ties: small,
      losses: small,
      gainPct: between(-100, 1e8),
      candidateHours: hours,
      baselineHours: hours,
      candidateFinishes: small,
      baselineFinishes: small,
      pValue: between(0, 1),
      candidateHarm: score,
      baselineHarm: score,
      rule: oneOf("current", "historical"),
    },
  );
  check(row.candidate !== row.baseline);
  const counts = [row.wins, row.ties, row.losses];
  const total = counts.reduce((n, v) => n + (v ?? 0), 0);
  check(total <= (row.completed ?? 16));
  if (counts.every(Number.isInteger) && row.completed != null)
    check(total === row.completed);
  if (["promoted", "queued"].includes(row.decision))
    check(row.status === "complete");
}
export function validateResearch(day, now = Date.now()) {
  fields(day, {
    version: oneOf(1),
    day: date,
    updated: time,
    active: optional(id),
    reason: optional(
      oneOf("supervised", "promoted", "retained", "pending", "evaluating"),
    ),
    promotion: optional((x) => typeof x === "object"),
    sessions: list(999),
    training: list(32),
    evaluations: list(32),
  });
  check(day.updated <= now + 60000 && Date.parse(day.day) <= day.updated);
  const seen = new Set();
  for (const row of day.sessions) {
    session(row);
    check(!seen.has(row.dispatch));
    seen.add(row.dispatch);
  }
  for (const row of day.training) training(row);
  for (const row of day.evaluations) evaluation(row);
  for (const row of [...day.sessions, ...day.training, ...day.evaluations]) {
    check(
      (row.started ?? 0) <= day.updated + 60000 &&
        (row.ended ?? 0) <= day.updated + 60000,
    );
  }
  if (day.promotion != null) {
    const p = day.promotion;
    fields(
      p,
      { from: id, to: id, at: time, dispatch: batch },
      { evaluationDay: date },
    );
    check(p.from !== p.to && p.at <= day.updated + 60000);
    const entry = day.sessions.find((s) => s.dispatch === p.dispatch);
    if (entry?.checkpoint) check(entry.checkpoint === p.to);
  }
  return day;
}

function keepsHistory(prior, next) {
  if (prior.promotion && !isDeepStrictEqual(prior.promotion, next.promotion))
    return false;
  const current = new Map(next.sessions.map((r) => [r.dispatch, r]));
  for (const row of prior.sessions) {
    const newer = current.get(row.dispatch);
    if (
      !newer ||
      (row.checkpoint && row.checkpoint !== newer.checkpoint) ||
      (row.status !== "running" && newer.status === "running") ||
      newer.completed < row.completed
    )
      return false;
  }
  for (const k of ["training", "evaluations"]) {
    if (next[k].length < prior[k].length) return false;
    for (const r of prior[k]) {
      if (
        k === "training" &&
        r.checkpoint &&
        !next[k].some((s) => s.kind === r.kind && s.checkpoint === r.checkpoint)
      )
        return false;
      if (
        k === "evaluations" &&
        !next[k].some(
          (s) => s.baseline === r.baseline && s.candidate === r.candidate,
        )
      )
        return false;
    }
  }
  return true;
}

// One atomic replacement per date. No eviction by session count or change of date.
export class ResearchStore {
  constructor(dir, now = Date.now()) {
    this.days = new Map();
    this.unreadable = new Set();
    this.dir = dir;
    if (!dir) return;
    try {
      mkdirSync(dir, { recursive: true, mode: 0o700 });
      for (const file of readdirSync(dir)) {
        if (!file.endsWith(".json") || !date(file.slice(0, -5))) continue;
        const name = file.slice(0, -5);
        try {
          const path = join(dir, file),
            stat = lstatSync(path);
          check(stat.isFile() && stat.size <= maxBytes);
          const d = validateResearch(
            JSON.parse(readFileSync(path, "utf8")),
            now,
          );
          check(d.day === name);
          this.days.set(name, d);
        } catch {
          this.unreadable.add(name);
        }
      }
    } catch {
      // A problem with the summary directory must not stop the game receiver.
      this.unavailable = true;
    }
  }
  view() {
    return {
      version: 1,
      days: [...this.days.values()].sort((a, b) => b.day.localeCompare(a.day)),
    };
  }
  put(d, now = Date.now()) {
    validateResearch(d, now);
    if (this.unavailable || this.unreadable.has(d.day)) return 503;
    const prior = this.days.get(d.day);
    if (prior) {
      if (isDeepStrictEqual(prior, d)) return 200;
      if (d.updated <= prior.updated || !keepsHistory(prior, d)) return 409;
    }
    if (this.dir) {
      const path = join(this.dir, d.day + ".json");
      const raw = JSON.stringify(d);
      check(Buffer.byteLength(raw) <= maxBytes);
      try {
        writeFileSync(path + ".tmp", raw, { mode: 0o600, flush: true });
        renameSync(path + ".tmp", path);
      } catch {
        return 503;
      }
    }
    this.days.set(d.day, d);
    return 200;
  }
}
