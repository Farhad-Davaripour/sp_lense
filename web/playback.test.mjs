import assert from "node:assert/strict";
import test from "node:test";

import { Playback } from "./playback.js";

class FakeTimers {
  time = 0;
  nextId = 1;
  tasks = new Map();

  now = () => this.time;

  setTimeout = (callback, delay) => {
    const id = this.nextId++;
    this.tasks.set(id, { at: this.time + delay, callback });
    return id;
  };

  clearTimeout = (id) => {
    this.tasks.delete(id);
  };

  advance(milliseconds) {
    const target = this.time + milliseconds;
    let count = 0;
    while (true) {
      const ready = [...this.tasks]
        .filter(([, task]) => task.at <= target)
        .sort((a, b) => a[1].at - b[1].at || a[0] - b[0])[0];
      if (!ready) break;
      if (++count > 10000) throw new Error("Timer loop did not settle");
      const [id, task] = ready;
      this.tasks.delete(id);
      this.time = task.at;
      task.callback();
    }
    this.time = target;
  }
}

test("orders out-of-order events, deduplicates, and drains only after playback", () => {
  const timers = new FakeTimers();
  const shown = [];
  const playback = new Playback({
    onEvent: (event) => shown.push(event.sequence ?? event.seq),
    timers,
    dwellMs: 1000,
  });

  assert.equal(playback.getState().live, true);
  assert.equal(playback.getState().drained, false);
  playback.ingest(
    [
      { sequence: 3, type: "result" },
      { sequence: 2, type: "action", label: "first copy" },
      { sequence: 2, type: "action", label: "duplicate copy" },
    ],
    { sourceComplete: true },
  );
  assert.deepEqual(shown, []);
  assert.equal(playback.getState().sourceComplete, true);
  assert.equal(playback.getState().drained, false);
  assert.equal(playback.getState().waitingForSequence, true);
  assert.equal(playback.getState().pending, 2);

  timers.advance(500);
  playback.ingest({ seq: 1, type: "start" });
  timers.advance(0);
  assert.deepEqual(shown, [1]);
  timers.advance(999);
  assert.deepEqual(shown, [1]);
  timers.advance(1);
  assert.deepEqual(shown, [1, 2]);
  timers.advance(1000);
  assert.deepEqual(shown, [1, 2, 3]);
  assert.equal(playback.getState().drained, true);
  assert.equal(playback.getState().live, false);

  playback.ingest({ sequence: 2, type: "late duplicate" });
  timers.advance(1000);
  assert.deepEqual(shown, [1, 2, 3]);
});

test("keeps a readable dwell across bursts and speed changes", () => {
  const timers = new FakeTimers();
  const shown = [];
  const playback = new Playback({
    onEvent: (event) => shown.push([event.sequence, timers.time]),
    timers,
    dwellMs: 1000,
    minDwellMs: 250,
  });
  playback.ingest([1, 2, 3, 4].map((sequence) => ({ sequence, type: "tick" })));
  timers.advance(0);
  assert.deepEqual(shown, [[1, 0]]);

  playback.setSpeed(4);
  timers.advance(249);
  assert.equal(shown.length, 1);
  timers.advance(1);
  assert.deepEqual(shown[1], [2, 250]);

  playback.setSpeed(100);
  timers.advance(249);
  assert.equal(shown.length, 2);
  timers.advance(1);
  assert.deepEqual(shown[2], [3, 500]);

  playback.setSpeed(0.5);
  timers.advance(1999);
  assert.equal(shown.length, 3);
  timers.advance(1);
  assert.deepEqual(shown[3], [4, 2500]);
});

test("pause, step, resume, and reset control emission without losing events", () => {
  const timers = new FakeTimers();
  const shown = [];
  const playback = new Playback({
    onEvent: (event) => shown.push(event.sequence),
    timers,
    dwellMs: 500,
  });
  playback.ingest([1, 2, 3].map((sequence) => ({ sequence, type: "tick" })));
  playback.complete();
  playback.pause();
  timers.advance(1000);
  assert.deepEqual(shown, []);

  assert.equal(playback.step(), true);
  assert.deepEqual(shown, [1]);
  assert.equal(playback.getState().paused, true);
  assert.equal(playback.step(), true);
  assert.deepEqual(shown, [1, 2]);
  assert.equal(playback.getState().drained, false);
  playback.resume();
  timers.advance(499);
  assert.deepEqual(shown, [1, 2]);
  timers.advance(1);
  assert.deepEqual(shown, [1, 2, 3]);
  assert.equal(playback.getState().drained, true);

  playback.reset({ startSequence: 10, paused: true });
  assert.equal(playback.getState().sourceComplete, false);
  assert.equal(playback.getState().nextSequence, 10);
  assert.equal(playback.getState().drained, false);
  assert.equal(playback.step(), false);
  playback.ingest({ sequence: 10, type: "new replay" });
  assert.equal(playback.step(), true);
  assert.deepEqual(shown, [1, 2, 3, 10]);
});

test("rejects malformed batches without partially changing the queue", () => {
  const timers = new FakeTimers();
  const playback = new Playback({ timers });
  assert.throws(
    () =>
      playback.ingest([
        { sequence: 1, type: "valid" },
        { sequence: 2, seq: 3, type: "conflict" },
      ]),
    /disagree/,
  );
  assert.equal(playback.getState().pending, 0);
  assert.throws(() => playback.setSpeed(0), /positive/);
  assert.throws(() => playback.ingest({ sequence: -1 }), /non-negative/);
  playback.complete();
  assert.equal(playback.getState().sourceComplete, true);
  assert.equal(playback.getState().drained, true);
});
