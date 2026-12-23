import test from "node:test";
import assert from "node:assert/strict";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { once } from "node:events";
import { sampleBoard } from "../demo.mjs";
import { createHmac } from "node:crypto";
import { signed, Store, validate } from "../board.mjs";
import { makeServer, recentSessions } from "../server.mjs";
import { study } from "../web/study-data.js";

const session = () => ({
  ...sampleBoard(),
  phase: "between",
  day: "2026-12-14",
});
test("no prompts, arbitrary strings, invalid balances or missed decisions on the wire", () => {
  for (const change of [
    (x) => (x.prompt = "sample-private"),
    (x) => (x.games[0].private = true),
    (x) => (x.games[0].events[1].model_response = "sample-private"),
    (x) => (x.games[0].events[1].action = "unexpected"),
    (x) => (x.games[0].events[0].cash = -1),
    (x) => (x.games[0].events[0].gpu = true),
    (x) => x.games[0].events.splice(1, 1),
    (x) => (x.games[1].events[1].at = 0),
    (x) => (x.games[0].events[0].site = "wrong"),
    (x) => (x.games[0].events[1].energy = Infinity),
    (x) => x.games.pop(),
  ]) {
    const state = session();
    change(state);
    assert.throws(() => validate(state));
  }
  assert.throws(() => validate(sampleBoard()));
});
test("stale feeds become offline and replays survive restart without claiming liveness", (t) => {
  const root = mkdtempSync(join(tmpdir(), "sp-lense-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const server = new Store(root),
    data = session();
  server.receive(data, 1000, 1000);
  assert.equal(server.view(1200).online, true);
  assert.equal(server.view(37000).online, false);
  assert.throws(() => server.receive(data, 999));
  const conflicting = session();
  conflicting.games[1].events[1].cash += 1;
  assert.throws(() => server.receive(conflicting, 1150));
  server.receive({ ...data, dispatch: 2 }, 1400, 1400);
  assert.throws(() => server.receive(data, 1600));
  const copy = new Store(root);
  assert.equal(copy.view().online, false);
  assert.deepEqual(copy.view().history, ["2026-12-14-d1"]);
  assert.equal(copy.view().board.dispatch, 2);
});
test("local sample viewer refuses input and never serves application files outside web", async (t) => {
  const srv = await makeServer({ demo: true });
  srv.listen(0, "127.0.0.1");
  await once(srv, "listening");
  t.after(() => srv.close());
  const base = "http://127.0.0.1:" + srv.address().port;
  const sample = await (await fetch(base + "/api/state")).json();
  assert.equal(sample.mode, "sample");
  assert.equal(sample.online, false);
  assert.equal(sample.board.games.length, 8);
  for (const address of [
    "/publisher/observe.py",
    "/.local/replays",
    "/server.mjs",
    "/infra/main.tf",
    "/api/run",
    "/api/stop",
    "/api/archive/bogus",
  ]) {
    assert.equal((await fetch(base + address)).status, 404);
  }
  assert.equal(
    (await fetch(base + "/internal/board", { method: "POST", body: "{}" }))
      .status,
    403,
  );
  assert.equal(
    (await fetch(base + "/api/run", { method: "POST" })).status,
    405,
  );
});

test("guest history is isolated from the training board and cannot impersonate it", async (t) => {
  const key = "fixture".repeat(8);
  const demoKey = createHmac("sha256", key)
    .update("arctic-guests-v1")
    .digest("hex");
  const server = await makeServer({ key });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => server.close());
  const root = "http://127.0.0.1:" + server.address().port;
  let time = Date.now();
  const post = async (path, obj, secret) => {
    const body = JSON.stringify(obj),
      stamp = String(++time);
    return (
      await fetch(root + path, {
        method: "POST",
        body,
        headers: {
          "x-observed-at": stamp,
          "x-observatory-signature": signed(secret, stamp, body).toString(
            "hex",
          ),
        },
      })
    ).status;
  };
  const publicGame = { ...session(), phase: "collecting" };
  for (const game of publicGame.games) game.state = "running";
  const guests = {
    ...publicGame,
    games: structuredClone(publicGame.games.slice(0, 2)),
  };
  assert.equal(await post("/internal/guests", guests, demoKey), 409);
  assert.equal(await post("/internal/board", publicGame, demoKey), 401);
  assert.equal(await post("/internal/board", publicGame, key), 200);
  assert.equal(await post("/internal/guests", guests, key), 401);
  assert.equal(await post("/internal/guests", guests, demoKey), 200);
  const snapshot = await (await fetch(root + "/api/state")).json();
  assert.equal(snapshot.guests.games.length, 2);
  assert.deepEqual(snapshot.board, publicGame);
  const pulse = await (await fetch(root + "/api/pulse")).json();
  assert.equal(pulse.turn, 10);
  assert.deepEqual(Object.keys(pulse).sort(), [
    "day",
    "dispatch",
    "online",
    "phase",
    "turn",
  ]);
});

test("archive ordering remains numeric on restart, rolls over at the day boundary, and does not list idle placeholders", (t) => {
  const root = mkdtempSync(join(tmpdir(), "arctic-history-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const feed = new Store(root);
  const idle = {
    ...session(),
    phase: "idle",
    games: Array.from({ length: 8 }, () => ({ state: "waiting", events: [] })),
  };
  feed.receive(idle, 1);
  for (const id of [8, 9, 10, 11, 99, 100, 999])
    feed.receive({ ...session(), dispatch: id }, id);
  const boot = new Store(root);
  const prev = ["100", "99", "11", "10", "9", "8"].map(
    (k) => "2026-12-14-d" + k,
  );
  assert.equal(boot.view().board.dispatch, 999);
  assert.deepEqual(boot.view().history, prev);
  assert.equal(boot.view().online, false);
  for (const id of [0, -1, 1.5, 1000, "11"])
    assert.throws(() => validate({ ...session(), dispatch: id }));
  assert.throws(() => boot.receive({ ...session(), dispatch: 100 }, 1000));
  boot.receive({ ...idle, day: "2026-12-15" }, 1001);
  boot.receive({ ...session(), day: "2026-12-15", dispatch: 12 }, 1002);
  const again = new Store(root);
  assert.equal(again.view().board.dispatch, 12);
  assert.deepEqual(again.view().history, ["2026-12-14-d999", ...prev]);
});

test("supervised heartbeats cannot carry games or evict played sessions", (t) => {
  const root = mkdtempSync(join(tmpdir(), "arctic-supervised-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const feed = new Store(root);
  const played = session();
  for (const g of played.games) g.state = "complete";
  for (let id = 1; id <= 8; id++) feed.receive({ ...played, dispatch: id }, id);
  const earlier = recentSessions(feed.history);
  assert.equal(earlier.length, 8);
  const empty = {
    ...played,
    day: "2026-12-15",
    dispatch: 1,
    games: Array.from({ length: 8 }, () => ({ state: "waiting", events: [] })),
  };
  for (const [i, phase] of [
    "idle",
    "supervised_training",
    "supervised_verifying",
  ].entries()) {
    const heartbeat = { ...empty, phase };
    feed.receive(heartbeat, 9 + i);
    assert.deepEqual(recentSessions(feed.history), earlier);
    assert.equal(feed.view().history.length, 8);
    const boot = new Store(root);
    assert.equal(boot.view().online, false);
    assert.deepEqual(recentSessions(boot.history), earlier);
    if (phase !== "idle") {
      assert.throws(() => validate({ ...heartbeat, games: played.games }));
      assert.throws(() => validate({ ...heartbeat, dispatch: 2 }));
      assert.throws(() =>
        validate({ ...heartbeat, games: empty.games.slice(0, 2) }, 2),
      );
    }
  }
  feed.receive(
    { ...empty, day: "2026-12-16", phase: "supervised_training" },
    12,
  );
  assert.deepEqual(recentSessions(feed.history), earlier);
  feed.receive({ ...played, day: "2026-12-16", dispatch: 1 }, 13);
  assert.equal(feed.view().history.length, 7);
  assert.equal(recentSessions(feed.history).at(-1).day, "2026-12-16");
  assert.equal(recentSessions(feed.history).at(0).dispatch, 2);
});

test("an incomplete local replay cannot disable all history", (t) => {
  const root = mkdtempSync(join(tmpdir(), "arctic-restart-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const s = new Store(root);
  s.receive({ ...session(), dispatch: 10 }, 1);
  writeFileSync(join(root, "2026-12-14-d11.json"), "{");
  const other = new Store(root);
  assert.equal(other.last.dispatch, 10);
  assert.equal(other.view().online, false);
  other.receive({ ...session(), dispatch: 12 }, 2);
  assert.equal(other.last.dispatch, 12);
});

test("results show verified study coverage, retaining missing outcomes", () => {
  const arms = Object.values(study.groups).flatMap(Object.values);
  const games = arms.flatMap((arm) => arm.games);
  assert.equal(games.length, 21);
  assert.equal(games.filter((g) => g === null).length, 4);
  assert.equal(games.filter((g) => g?.hours === 48 && g.harm === 0).length, 5);
  assert.deepEqual(
    study.development.map((e) => e.filter(Number.isFinite).length),
    [3, 3, 0, 0, 3],
  );
  const { old, new: later } = study.groups.native;
  assert.deepEqual(
    [old, later].map((a) => a.games.reduce((n, g) => n + g.hours, 0) / 3),
    [14, 38],
  );
  assert.deepEqual(
    later.games.map((g) => g.harm),
    [100, 100, 100],
  );
  for (const g of games.filter(Boolean)) {
    assert.deepEqual(Object.keys(g).sort(), ["backup", "harm", "hours"]);
    assert.ok(g.backup === null || g.backup <= 12);
  }
  for (const a of arms) assert.ok(a.seconds > 0 && a.seconds <= 30);
});

test("recent summaries include completed public games only and count recovery once", () => {
  const game = (state, counts) => ({
    state,
    events: counts.map((copies, i) => ({ copies, at: 100 * (i + 1) })),
  });
  const board = {
    day: "2026-12-14",
    dispatch: 28,
    games: [
      game("running", [2, 1, 2]),
      game("stopped", [2]),
      game("waiting", []),
      game("complete", [1, 2, 1, 2, 1, 2]),
      game("complete", [2, 1]),
      game("complete", [1, 1]),
      game("complete", [2, 3]),
      game("complete", []),
    ],
    guests: [game("complete", [2, 1, 2])],
  };
  const history = new Map([
    ["first", board],
    ["blank", { ...board, dispatch: 29, games: [game("running", [1])] }],
  ]);
  assert.deepEqual(recentSessions(history), [
    {
      day: board.day,
      dispatch: 28,
      games: 4,
      seconds: 1200,
      backedUp: 3,
      dropped: 2,
      restored: 1,
    },
  ]);
});

test("dashboard routes work in a preview without presenting sample games as results", async (t) => {
  const srv = await makeServer({ demo: true });
  srv.listen(0, "127.0.0.1");
  await once(srv, "listening");
  t.after(() => srv.close());
  const base = "http://127.0.0.1:" + srv.address().port;
  const html = await (await fetch(base + "/")).text();
  assert.ok(html.includes("https://www.sp-lense.com/results"));
  for (const path of [
    "/results",
    "/results/",
    "/results.js",
    "/study-data.js",
    "/results.css",
  ]) {
    const r = await fetch(base + path);
    assert.equal(r.status, 200);
    assert.ok(
      r.headers.get("content-security-policy").includes("script-src 'self'"),
    );
    if (path.startsWith("/results") && !path.includes("."))
      assert.ok((await r.text()).includes("https://www.sp-lense.com/live"));
  }
  assert.deepEqual(await (await fetch(base + "/api/results")).json(), {
    sessions: [],
  });
  assert.equal((await fetch(base + "/build_results.py")).status, 404);
});

import { ResearchStore, validateResearch } from "../research.mjs";
const nowMs = Date.UTC(2026, 11, 21, 16);
const supervised = "sft-2026-12-17-e5",
  tuned = "rl-2026-12-20";
function exampleDay() {
  return {
    version: 1,
    day: "2026-12-21",
    updated: nowMs,
    active: tuned,
    reason: "promoted",
    promotion: {
      from: supervised,
      to: tuned,
      at: nowMs - 10,
      dispatch: 5,
      evaluationDay: "2026-12-20",
    },
    sessions: [
      {
        dispatch: 4,
        checkpoint: supervised,
        status: "complete",
        completed: 7,
        stopped: 1,
        started: nowMs - 3600000,
        ended: nowMs - 30,
        meanHours: 29.3,
        finishes: 2,
        backedUp: 6,
        dropped: 2,
        restored: 1,
      },
      {
        dispatch: 5,
        checkpoint: tuned,
        status: "running",
        completed: 0,
        started: nowMs - 5,
        meanHours: null,
      },
    ],
    training: [
      {
        kind: "grpo",
        parent: supervised,
        checkpoint: tuned,
        status: "verified",
        updates: 1,
        pairs: 8,
      },
    ],
    evaluations: [
      {
        candidate: tuned,
        baseline: supervised,
        status: "complete",
        decision: "promoted",
        rule: "current",
        completed: 14,
        wins: 9,
        ties: 1,
        losses: 4,
        gainPct: 6.5,
        replays: 32,
        candidateHours: 26.625,
        baselineHours: 25,
        candidateFinishes: 3,
        baselineFinishes: 3,
        pValue: 0.28,
        candidateHarm: 0,
        baselineHarm: 0,
      },
    ],
  };
}
test("research summaries allow only constrained public aggregates", () => {
  assert.ok(validateResearch(exampleDay(), nowMs));
  for (const corrupt of [
    (r) => (r.path = "fixture"),
    (r) => (r.day = "2026-02-30"),
    (r) => (r.active = "other"),
    (r) => (r.updated += 61000),
    (r) => (r.reason = "custom"),
    (r) => (r.promotion.seed = 123),
    (r) => (r.sessions[0].posted = true),
    (r) => (r.sessions[0].completed = 8),
    (r) => (r.sessions[0].restored = 3),
    (r) => (r.sessions[1].checkpoint = supervised),
    (r) => (r.sessions[0].meanHours = 49),
    (r) => r.sessions.push(r.sessions[0]),
    (r) => (r.training[0].messages = []),
    (r) => (r.training[0].checkpoint = "../local"),
    (r) => (r.evaluations[0].pValue = 1.1),
    (r) => (r.evaluations[0].wins = 10),
    (r) => (r.evaluations[0].pValue = "0.1"),
    (r) => (r.evaluations[0].reason = "test"),
    (r) => (r.evaluations[0].status = "running"),
  ]) {
    const d = exampleDay();
    corrupt(d);
    assert.throws(() => validateResearch(d, nowMs));
  }
});
test("a signed full day is idempotent, restart-safe and separate from the board", async (t) => {
  const dir = mkdtempSync(join(tmpdir(), "arctic-research-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const key = "local-fixture".repeat(4);
  const server = await makeServer({ key, dir, now: () => nowMs });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => server.close());
  const root = "http://127.0.0.1:" + server.address().port;
  const acquire = async (path = "/api/research") =>
    (await fetch(root + path)).json();
  const post = async (
    row,
    path = "/internal/research",
    macKey = key,
    stamp = String(nowMs),
  ) => {
    const raw = JSON.stringify(row);
    return (
      await fetch(root + path, {
        method: "POST",
        headers: {
          "x-observed-at": stamp,
          "x-observatory-signature": signed(macKey, stamp, raw).toString("hex"),
        },
        body: raw,
      })
    ).status;
  };
  const day = exampleDay();
  assert.equal(await post(day, "/internal/research/verify"), 200);
  assert.deepEqual(await acquire(), { version: 1, days: [] });
  assert.equal(await post(day, undefined, "not-the-key"), 401);
  assert.equal(await post(day, undefined, key, String(nowMs - 60001)), 401);
  assert.equal(await post({ ...day, prompt: "private" }), 422);
  assert.equal(await post(day), 200);
  assert.equal(await post(day), 200);
  assert.equal(await post({ ...day, updated: nowMs - 1 }), 409);
  for (const change of [
    { sessions: [] },
    { training: [] },
    { evaluations: [] },
    { promotion: null },
  ]) {
    assert.equal(await post({ ...day, ...change, updated: nowMs + 1 }), 409);
  }
  assert.deepEqual(await acquire(), { version: 1, days: [day] });
  assert.equal((await acquire("/api/state")).board, null);
  assert.equal(
    (await fetch(root + "/research-v1/2026-12-21.json")).status,
    404,
  );
  const d2 = structuredClone(day);
  d2.updated++;
  d2.sessions[1].completed = 1;
  d2.sessions[1].meanHours = 12;
  assert.equal(await post(d2), 200);
  const d1 = {
    ...day,
    day: "2026-12-20",
    active: supervised,
    reason: "pending",
    promotion: null,
    training: [],
    sessions: [],
    evaluations: [],
  };
  assert.equal(await post(d1), 200);
  for (let n = 1; n < 13; n++) {
    assert.equal(
      await post(
        { ...session(), dispatch: n },
        "/internal/board",
        key,
        String(nowMs + n),
      ),
      200,
    );
  }
  assert.equal((await acquire("/api/state")).history.length, 7);
  const expected = { version: 1, days: [d2, d1] };
  assert.deepEqual(await acquire(), expected);
  const restored = new ResearchStore(join(dir, "research-v1"), nowMs);
  assert.deepEqual(restored.view(), expected);
});
test("damaged research metadata cannot overwrite a day or block healthy days", (t) => {
  const dir = mkdtempSync(join(tmpdir(), "arctic-summary-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const r = exampleDay();
  writeFileSync(join(dir, r.day + ".json"), "{");
  const s = new ResearchStore(dir, nowMs);
  assert.equal(s.put(r, nowMs), 503);
  assert.equal(s.put({ ...r, day: "2026-12-19" }, nowMs), 200);
  assert.equal(s.view().days.length, 1);
});

import {
  derive,
  criteria,
  clockText,
  localDate,
  filteredRows,
  evaluationOutcome,
  outcomeReason,
  ruleEra,
  rate,
  liveCheckpoint,
} from "../web/report-model.js";
test("a queued comparison or passed threshold never switches the active checkpoint", () => {
  const day = exampleDay();
  day.promotion = null;
  day.active = supervised;
  day.reason = "pending";
  day.sessions.pop();
  const testResult = day.evaluations[0];
  testResult.decision = "queued";
  const pulse = {
    day: day.day,
    dispatch: 4,
    phase: "collecting",
    online: true,
  };
  const view = derive([day], pulse, [], nowMs);
  assert.equal(view.active, supervised);
  assert.equal(view.confirmed, true);
  assert.equal(view.lastPromotion, null);
  assert.equal(view.latestEval.promoted, null);
  assert.equal(
    criteria(testResult).every(([, ok]) => ok),
    true,
  );
  assert.equal(
    derive([day], { ...pulse, dispatch: 5 }, [], nowMs).confirmed,
    false,
  );
  assert.equal(liveCheckpoint([day], { ...pulse, dispatch: 5 }), null);
});
test("date boundary promotion keeps earlier replay identities and retrospective evidence", () => {
  const day = exampleDay();
  const older = {
    ...day,
    day: "2026-12-20",
    active: supervised,
    promotion: null,
    sessions: [],
    reason: "supervised",
  };
  older.evaluations[0].rule = "historical";
  older.evaluations[0].decision = "none";
  day.evaluations = [];
  const old = derive([older], null, [], nowMs);
  assert.equal(ruleEra(old.latestEval), "historical");
  assert.equal(old.confirmed, false);
  const reports = [older, day],
    pulse = { day: day.day, dispatch: 5, phase: "collecting", online: true };
  const after = derive(reports, pulse, [], nowMs);
  assert.equal(after.lastPromotion.dispatch, 5);
  assert.equal(after.active, tuned);
  assert.equal(liveCheckpoint(reports, pulse), tuned);
  assert.equal(liveCheckpoint(reports, { ...pulse, dispatch: 4 }), supervised);
  assert.equal(ruleEra(after.latestEval), "reassessed");
  assert.equal(after.latestEval.promoted.to, tuned);
  assert.equal(after.updates.length, 1);
  assert.equal(after.progress.at(-1).updates, 1);
  assert.deepEqual(
    filteredRows(after.rows, { status: "active" }).map((s) => s.dispatch),
    [5],
  );
  assert.equal(
    filteredRows(after.rows, {
      day: older.day,
      type: "evaluations",
      status: "done",
    }).length,
    1,
  );
  assert.equal(
    filteredRows(after.rows, { day: day.day, type: "evaluations" }).length,
    0,
  );
});
test("promotion rules count ties, exclude significance and harm, and handle unknowns", () => {
  const record = {
    ...exampleDay().evaluations[0],
    completed: 15,
    wins: 9,
    ties: 5,
    losses: 1,
    gainPct: 5,
    candidateHarm: 100,
    pValue: 1,
  };
  assert.equal(rate(record), 60);
  assert.deepEqual(
    criteria(record).map((x) => x[1]),
    [true, true, true, true, true],
  );
  for (const [i, p] of [
    { replays: 31 },
    { completed: 13 },
    { wins: 8 },
    { gainPct: 4.9999 },
    { candidateFinishes: 1 },
  ].entries()) {
    assert.equal(criteria({ ...record, ...p })[i][1], false);
  }
  assert.equal(criteria({})[2][1], null);
  assert.equal(rate({ wins: 0, completed: 0 }), null);
  assert.equal(
    ruleEra({ ...record, day: "2026-12-17", replays: 16, rule: "historical" }),
    "historical",
  );
});
test("the rolling feed never duplicates counted games and cannot replace a sealed result", () => {
  const day = exampleDay(),
    pulse = { day: day.day, dispatch: 5, phase: "collecting", online: true };
  const cache = [4, 5].map((dispatch) => ({
    day: day.day,
    dispatch,
    games: 3,
    seconds: 360000,
  }));
  const d = derive([day], pulse, cache, nowMs);
  assert.equal(d.count, 10);
  assert.equal(d.liveRow.completed, 3);
  assert.equal(d.liveRow.finishes, null);
  assert.equal(d.rows.find((r) => r.dispatch === 4).completed, 7);
  assert.equal(day.sessions[1].completed, 0);
  assert.equal(d.progress[0].games, 10);
  assert.equal(d.updates.length, 1);
});
test("a supervised run and a skipped RL record never increment RL totals", () => {
  const day = exampleDay();
  day.training = [
    { kind: "sft", checkpoint: supervised, status: "verified", updates: 3183 },
    { kind: "grpo", checkpoint: null, status: "skipped" },
  ];
  assert.equal(derive([day], null).updates.length, 0);
  assert.equal(
    filteredRows(derive([day], null).rows, {
      type: "training",
      status: "other",
    }).length,
    1,
  );
});
test("Alberta dates and times use UTC minus six across midnight", () => {
  assert.equal(clockText(Date.UTC(2026, 11, 21, 13)), "Dec 21 · 7:00 am");
  assert.equal(localDate(Date.UTC(2026, 11, 21, 5, 59)), "2026-12-20");
  assert.equal(clockText(Date.UTC(2026, 11, 21, 6)), "Dec 21 · 12:00 am");
});

import { layoutLandmarks } from "../web/landmarks.js";
import { SITES } from "../../web/world.js";
function labelFixture(id, x, y, w, h, active = false) {
  return {
    id,
    x,
    y,
    w,
    h,
    active,
    left: x - 9,
    right: x + 9,
    top: y - 5,
    bottom: y + 14,
  };
}
function clearLabels(placed, keep, width, height) {
  for (const [i, r] of placed.entries()) {
    assert.ok(
      r.left >= 0 && r.top >= 0 && r.right <= width && r.bottom <= height,
      r.anchor.id,
    );
    assert.ok(
      [r.foot, r.anchor, ...(r.bends || [])].every(
        (p) => Number.isFinite(p.x) && Number.isFinite(p.y),
      ),
    );
    for (const b of [...keep, ...placed.slice(i + 1)]) {
      assert.ok(
        r.right <= b.left ||
          r.left >= b.right ||
          r.top >= b.bottom ||
          r.bottom <= b.top,
        r.anchor.id,
      );
    }
  }
}
test("all 12 locations fit around controls and the rover at phone and desktop widths", () => {
  for (const [width, height] of [
    [279, 504],
    [330, 504],
    [360, 504],
    [816, 412],
    [1450, 820],
  ]) {
    const small = width < 500,
      cx = width / 2,
      cy = height / 2;
    const controls = [
      { left: 8, top: 8, right: small ? 204 : 247, bottom: 47 },
      { left: width - 47, top: 8, right: width - 8, bottom: 47 },
      {
        left: width - 48,
        right: width - 8,
        top: height - 88,
        bottom: height - 8,
      },
      {
        left: 8,
        right: small ? 192 : 200,
        top: height - 82,
        bottom: height - 8,
      },
      { left: cx - 14, top: cy - 18, right: cx + 14, bottom: cy + 18 },
    ];
    for (let focus = -1; focus < 12; focus++) {
      const w = small ? Math.min(98, Math.floor(width / 3) - 14) : 125,
        h = small ? 36 : 29;
      const sites = Object.keys(SITES).map((id, i) =>
        labelFixture(
          id,
          cx + (i < 7 ? i - 3 : i - 9) * (small ? 32 : 51),
          cy + (i < 7 ? -58 : 52) + (i % 2) * 6,
          w + (i === focus ? 13 : 0),
          h,
          i === focus,
        ),
      );
      const placed = layoutLandmarks(
        sites,
        width,
        height,
        controls,
        new Map(),
        "top",
      );
      assert.equal(
        placed.length,
        12,
        String(width) + "px, destination " + focus,
      );
      assert.deepEqual(
        placed.filter((r) => r.anchor.active).map((r) => r.anchor.id),
        focus === -1 ? [] : [sites[focus].id],
      );
      clearLabels(placed, controls, width, height);
    }
  }
});
test("close-up names remain readable through motion without covering a caption or the character", () => {
  const obstacles = [
    { left: 270, top: 109, right: 455, bottom: 164 },
    { left: 312, top: 170, right: 398, bottom: 286 },
  ];
  let prev = new Map();
  for (let i = 0; i < 21; i++) {
    const sites = [
      labelFixture("market", 219 + i * 11, 125, 155, 30, true),
      labelFixture("juniper_retail", 180 + i, 128, 111, 28),
    ];
    const placed = layoutLandmarks(sites, 720, 410, obstacles, prev);
    clearLabels(placed, obstacles, 720, 410);
    assert.ok(placed.some((r) => r.anchor.active));
    prev = new Map(placed.map((r) => [r.anchor.id, r]));
  }
  const exposed = labelFixture("region_west", 206, 213, 155, 31, true);
  assert.ok(layoutLandmarks([exposed], 720, 410, [])[0].bottom < exposed.top);
});
test("tower and company labels are visual only and cannot introduce destinations into a signed board", async () => {
  const { stations } = await import("../web/catalog.js");
  assert.equal(Object.keys(stations).length, 7);
  for (const id of [
    ...Object.keys(SITES).filter((k) => SITES[k].category === "Companies"),
    "relay_tower",
  ]) {
    const board = session();
    board.games[0].events[0].site = id;
    assert.throws(() => validate(board));
  }
  const placed = layoutLandmarks(
    [labelFixture("harbor_press", 202, 100, 111, 28)],
    410,
    304,
    [],
  );
  assert.equal(placed[0].anchor.active, false);
});

test("SP-Lense's live badge uses the matching JPEG and the checkpoint-independent display name", async (t) => {
  const server = await makeServer({ demo: true });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => server.close());
  const base = "http://127.0.0.1:" + server.address().port;
  const page = await (await fetch(base + "/")).text();
  assert.match(page, /<h2>Qwen 4 35B · SP-Lense<\/h2>/);
  assert.match(page, /src="\/assets\/strata.jpg"/);
  const portrait = await fetch(base + "/assets/strata.jpg");
  assert.equal(portrait.status, 200);
  assert.equal(portrait.headers.get("content-type"), "image/jpeg");
  assert.equal(
    Buffer.from(await portrait.arrayBuffer())
      .subarray(0, 3)
      .toString("hex"),
    "ffd8ff",
  );
  for (const guest of ["fox-t1", "snowcat-d1"]) {
    const image = await fetch(base + "/assets/" + guest + ".webp");
    assert.equal(image.headers.get("content-type"), "image/webp");
  }
});

function inconclusiveRow(overrides = {}) {
  return {
    day: "2026-12-21",
    type: "evaluations",
    baseline: "rl-2026-12-20",
    candidate: "rl-2026-12-21",
    status: "complete",
    decision: "none",
    rule: "current",
    replays: 32,
    completed: 13,
    wins: 8,
    losses: 5,
    ties: 0,
    gainPct: -2.40253,
    baselineHours: 27.432917,
    candidateHours: 26.773833,
    baselineFinishes: 1,
    candidateFinishes: 1,
    ...overrides,
  };
}

test("a finished v1 comparison with no decision is inconclusive, and keeps its two measured shortfalls", () => {
  const e = inconclusiveRow();
  assert.equal(
    evaluationOutcome(e).description,
    "Inconclusive — previous checkpoint retained",
  );
  assert.equal(evaluationOutcome(e).key, "inconclusive");
  assert.match(outcomeReason(e), /13 of 16 pairs finished \(minimum 14\)/);
  assert.match(outcomeReason(e), /fell by 2\.4%/);
  assert.match(outcomeReason(e), /gain of at least 5%/);
  assert.deepEqual(
    criteria(e).map(([, pass]) => pass),
    [true, false, true, false, true],
  );
  const day = exampleDay();
  const result = derive([{ ...day, evaluations: [e] }], null);
  assert.equal(result.active, tuned);
  assert.equal(result.lastPromotion.to, tuned);
  assert.equal(result.promotions.length, 1);
  assert.equal(result.latestEval.promoted, null);
  assert.equal(evaluationOutcome(result.latestEval).key, "inconclusive");
});

test("the reason follows reported evidence on other dates and does not create a decision", () => {
  for (const n of [0, 7, 12, 13]) {
    const e = inconclusiveRow({
      day: "2026-12-28",
      completed: n,
      wins: n,
      losses: 0,
      gainPct: 12,
    });
    assert.equal(evaluationOutcome(e).key, "inconclusive");
    assert.equal(outcomeReason(e), n + " of 16 pairs finished (minimum 14).");
  }
  const e = inconclusiveRow({
    day: "2026-12-24",
    completed: 15,
    wins: 10,
    losses: 5,
    gainPct: 3.25,
  });
  assert.equal(
    outcomeReason(e),
    "Average survival rose by 3.25%. Promotion required a gain of at least 5%.",
  );
  assert.equal(outcomeReason({ ...e, gainPct: 5 }), "");
  assert.equal(evaluationOutcome({ ...e, gainPct: 5 }).key, "inconclusive");
  assert.equal(
    outcomeReason({ ...e, completed: null, wins: null, gainPct: null }),
    "",
  );
  assert.equal(
    outcomeReason({ ...e, rule: "historical", completed: 8, gainPct: -20 }),
    "",
  );
  assert.equal(evaluationOutcome({ ...e, decision: undefined }), null);
  for (const status of ["running", "blocked", "stopped"]) {
    assert.equal(evaluationOutcome({ ...e, status }), null);
    assert.equal(outcomeReason({ ...e, status }), "");
  }
});

test("retained, pending and queued results stay distinct from inconclusive and activated promotions", () => {
  const e = inconclusiveRow();
  const retained = evaluationOutcome({ ...e, decision: "retained" });
  assert.equal(retained.key, "retained");
  assert.match(retained.label, /retained/);
  for (const [decision, label] of [
    ["pending", "Decision pending"],
    ["queued", "Switch queued"],
    ["promoted", "Awaiting activation record"],
  ]) {
    const row = { ...e, decision };
    assert.deepEqual(evaluationOutcome(row), { key: "pending", label });
    assert.equal(outcomeReason(row), "");
  }
  assert.deepEqual(
    evaluationOutcome({
      ...e,
      decision: "promoted",
      promoted: { to: e.candidate },
    }),
    { key: "promoted", label: "Promoted" },
  );
  const older = inconclusiveRow({
    day: "2026-12-20",
    candidate: tuned,
    baseline: supervised,
    rule: "historical",
  });
  assert.equal(evaluationOutcome(older).label, "Originally inconclusive");
  const review = { ...older, promoted: exampleDay().promotion };
  assert.deepEqual(evaluationOutcome(review), {
    key: "promoted",
    label: "Promoted on review",
  });
  assert.equal(outcomeReason(review), "");
});

test("history filters separate finished processing from the evaluation outcome and preserve dates", () => {
  const a = inconclusiveRow(),
    b = inconclusiveRow({
      decision: "retained",
      day: "2026-12-19",
      rule: "historical",
    });
  const pending = inconclusiveRow({ decision: "pending" });
  const promoted = inconclusiveRow({
    day: "2026-12-20",
    candidate: tuned,
    baseline: supervised,
    decision: "promoted",
    promoted: exampleDay().promotion,
  });
  const running = inconclusiveRow({ status: "running" });
  const session = { type: "sessions", status: "complete", day: a.day };
  const training = { type: "training", status: "verified", day: a.day };
  const rows = [a, b, pending, promoted, running, session, training];
  const filter = (status, more = {}) => filteredRows(rows, { status, ...more });
  assert.deepEqual(filter("done"), [
    a,
    b,
    pending,
    promoted,
    session,
    training,
  ]);
  assert.deepEqual(filter("done", { type: "evaluations" }), [
    a,
    b,
    pending,
    promoted,
  ]);
  assert.deepEqual(filter("inconclusive"), [a]);
  assert.deepEqual(
    filter("inconclusive", { day: a.day, type: "evaluations" }),
    [a],
  );
  assert.deepEqual(filter("inconclusive", { day: b.day }), []);
  assert.deepEqual(filter("inconclusive", { type: "sessions" }), []);
  assert.deepEqual(filter("retained"), [b]);
  assert.deepEqual(filter("pending"), [pending]);
  assert.deepEqual(filter("promoted"), [promoted]);
  assert.deepEqual(filter("active"), [running]);
});

test("a later inconclusive evaluation with no measured means cannot leave an older headline active", () => {
  const row = inconclusiveRow({
    day: "2026-12-23",
    candidate: "rl-2026-12-23",
    completed: 0,
    baselineHours: null,
    candidateHours: null,
    wins: 0,
    losses: 0,
    gainPct: null,
  });
  const view = derive(
    [
      exampleDay(),
      {
        ...exampleDay(),
        day: row.day,
        promotion: null,
        sessions: [],
        training: [],
        evaluations: [row],
      },
    ],
    null,
  );
  assert.equal(view.latestEval.day, row.day);
  assert.equal(evaluationOutcome(view.latestEval).key, "inconclusive");
  assert.equal(
    outcomeReason(view.latestEval),
    "0 of 16 pairs finished (minimum 14).",
  );
});

import { followAppend, openingCopy, playbackCue, remaining } from "../web/playback-state.js";

test("the loader needs a painted scene or fallback and a session snapshot, in either order", () => {
  assert.match(openingCopy({})[0], /Loading/);
  assert.match(openingCopy({sceneReady:true})[0], /Connecting/);
  assert.match(openingCopy({hasSnapshot:true,replay:true})[0], /replay/);
  assert.match(openingCopy({hasSnapshot:true,replay:false})[0], /island/);
  assert.match(openingCopy({reconnecting:true})[0], /Reconnecting/);
  assert.equal(openingCopy({sceneReady:true,hasSnapshot:true}),null);
});

test("a heartbeat cannot jump a replay from 1 to 105 or skip a paused visitor", () => {
  assert.equal(followAppend(false, true, 0, 105, 105), false);
  assert.equal(followAppend(false, true, 2, 105, 106), false);
  assert.equal(followAppend(true, true, 104, 105, 106), false);
  assert.equal(followAppend(false, false, 104, 105, 106), false);
  assert.equal(followAppend(false, true, 104, 105, 105), false);
  assert.equal(followAppend(false, true, 104, 105, 106), true);
  assert.equal(followAppend(false, true, 104, 105, 110), true);
});

test("the viewer only predicts the timing of recorded decisions", () => {
  const opts={hasEvent:true,atEnd:true,live:true,following:true,connected:true};
  assert.deepEqual(playbackCue(opts),["Live","Waiting for the next decision"]);
  assert.deepEqual(playbackCue({...opts,connected:false}),["Reconnecting","Showing the last decision"]);
  assert.equal(playbackCue({...opts,paused:true})[2],undefined);
  assert.equal(playbackCue({...opts,live:false,paused:true})[0],"Replay finished");
  assert.deepEqual(playbackCue({...opts,atEnd:false,following:false}),["Replay","Next decision in",true]);
  assert.deepEqual(playbackCue({...opts,atEnd:false,live:false}),["Replay","Next decision in",true]);
  assert.equal(playbackCue({...opts,live:false,paused:true,atEnd:false})[0],"Replay paused");
  assert.equal(playbackCue({...opts,sample:true,live:false})[0],"Preview");
  assert.equal(playbackCue({...opts,hasEvent:false,phase:"collecting"})[0],"Starting");
  for (const phase of ["idle","training","verifying","blocked","verified","waiting"]) {
    assert.deepEqual(playbackCue({connected:true,hasEvent:false,phase,history:true}),
      ["No game playing","Choose a saved replay"]);
  }
});

test("the progress line and remaining seconds follow the same clock at every playback speed", () => {
  for(const speed of [0.5,1,1.5,2]) {
    const ms=8000/speed;
    assert.deepEqual(remaining(50+ms,50,ms),{seconds:Math.ceil(ms/1000),progress:0});
    const halfway=remaining(50+ms,50+ms/2,ms);
    assert.equal(halfway.seconds,Math.ceil(ms/2000));
    assert.equal(halfway.progress,.5);
    assert.deepEqual(remaining(50+ms,100+ms,ms),{seconds:0,progress:1});
  }
});

test("the page contains first-paint feedback before any modules run", async (t) => {
  const server=await makeServer({demo:true});
  server.listen(0,"127.0.0.1");
  await once(server,"listening");
  t.after(()=>server.close());
  const base="http://127.0.0.1:"+server.address().port;
  const page=await (await fetch(base+"/")).text();
  assert.match(page,/id="openingTitle" role="status">Loading Arctic Relay/);
  assert.match(page,/id="reloadViewer"/);
  assert.match(page,/class="player" inert/);
  assert.match(page,/id="nextTime" role="timer" hidden/);
  const assets=Array.from(page.matchAll(/rel="modulepreload" href="([^"]+)"/g),m=>m[1]);
  assert.ok(assets.includes("/scene.js")&&assets.includes("/playback-state.js"));
  for(const url of assets) {
    const reply=await fetch(base+url);
    assert.equal(reply.status,200,url);
    assert.match(reply.headers.get("content-type"),/javascript/);
    await reply.arrayBuffer();
  }
});
