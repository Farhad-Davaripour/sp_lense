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
