/**
 * Plays an already-sanitized visual event stream in sequence order.
 *
 * The server owns redaction. Callers must pass only public projection events;
 * this class deliberately does not inspect or expose raw research records.
 * Sequences start at 1 by default. Set startSequence to cursor + 1 when
 * resuming a replay from a known cursor.
 */
export class Playback {
  constructor({
    onEvent = () => {},
    onState = () => {},
    startSequence = 1,
    dwellMs = 1000,
    minDwellMs = 250,
    speed = 1,
    timers = {},
  } = {}) {
    if (typeof onEvent !== "function" || typeof onState !== "function") {
      throw new TypeError("onEvent and onState must be functions");
    }
    this._validateSequence(startSequence);
    this._validatePositive(dwellMs, "dwellMs");
    this._validatePositive(minDwellMs, "minDwellMs");
    this._validatePositive(speed, "speed");
    if (minDwellMs > dwellMs) {
      throw new RangeError("minDwellMs cannot exceed dwellMs");
    }

    this._onEvent = onEvent;
    this._onState = onState;
    this._dwellMs = dwellMs;
    this._minDwellMs = minDwellMs;
    this._speed = speed;
    this._now = timers.now ?? (() => Date.now());
    this._setTimeout =
      timers.setTimeout ?? ((fn, ms) => globalThis.setTimeout(fn, ms));
    this._clearTimeout =
      timers.clearTimeout ?? ((id) => globalThis.clearTimeout(id));
    for (const [name, callback] of [
      ["timers.now", this._now],
      ["timers.setTimeout", this._setTimeout],
      ["timers.clearTimeout", this._clearTimeout],
    ]) {
      if (typeof callback !== "function") {
        throw new TypeError(name + " must be a function");
      }
    }

    this._pending = new Map();
    this._nextSequence = startSequence;
    this._lastSequence = startSequence - 1;
    this._lastEmittedAt = null;
    this._sourceComplete = false;
    this._paused = false;
    this._timer = null;
    this._publishState();
  }

  _validateSequence(value) {
    if (!Number.isSafeInteger(value) || value < 0) {
      throw new RangeError(
        "Event sequences must be non-negative safe integers",
      );
    }
  }

  _validatePositive(value, name) {
    if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) {
      throw new RangeError(name + " must be a finite positive number");
    }
  }

  _eventSequence(event) {
    if (event === null || typeof event !== "object" || Array.isArray(event)) {
      throw new TypeError("Each event must be an object");
    }
    const sequence = event.sequence ?? event.seq;
    this._validateSequence(sequence);
    if (
      event.sequence !== undefined &&
      event.seq !== undefined &&
      event.sequence !== event.seq
    ) {
      throw new RangeError("Event sequence and seq disagree");
    }
    return sequence;
  }

  _effectiveDwell() {
    return Math.max(this._minDwellMs, this._dwellMs / this._speed);
  }

  _clearScheduled() {
    if (this._timer !== null) {
      this._clearTimeout(this._timer);
      this._timer = null;
    }
  }

  _schedule() {
    if (
      this._paused ||
      this._timer !== null ||
      !this._pending.has(this._nextSequence)
    ) {
      return;
    }
    const due =
      this._lastEmittedAt === null
        ? this._now()
        : this._lastEmittedAt + this._effectiveDwell();
    const delay = Math.max(0, due - this._now());
    this._timer = this._setTimeout(() => {
      this._timer = null;
      if (!this._paused) {
        this._emitNext();
      }
    }, delay);
  }

  _emitNext() {
    const event = this._pending.get(this._nextSequence);
    if (event === undefined) {
      return false;
    }
    this._pending.delete(this._nextSequence);
    this._lastSequence = this._nextSequence;
    this._nextSequence += 1;
    this._lastEmittedAt = this._now();
    try {
      this._onEvent(event);
    } finally {
      this._publishState();
      this._schedule();
    }
    return true;
  }

  _publishState() {
    this._onState(this.getState());
  }

  /**
   * Add sanitized events. Out-of-order events wait for the missing sequence.
   * Repeated sequence numbers are ignored, with the first copy retained.
   */
  ingest(events, { sourceComplete = false } = {}) {
    const batch = Array.isArray(events) ? events : [events];
    const normalized = batch.map((event) => ({
      sequence: this._eventSequence(event),
      event: { ...event },
    }));
    if (typeof sourceComplete !== "boolean") {
      throw new TypeError("sourceComplete must be a boolean");
    }
    for (const row of normalized) {
      if (
        row.sequence >= this._nextSequence &&
        !this._pending.has(row.sequence)
      ) {
        this._pending.set(row.sequence, row.event);
      }
    }
    if (sourceComplete) {
      this._sourceComplete = true;
    }
    this._publishState();
    this._schedule();
    return this.getState();
  }

  complete() {
    return this.ingest([], { sourceComplete: true });
  }

  pause() {
    this._clearScheduled();
    this._paused = true;
    this._publishState();
    return this.getState();
  }

  resume() {
    this._paused = false;
    this._publishState();
    this._schedule();
    return this.getState();
  }

  setSpeed(speed) {
    this._validatePositive(speed, "speed");
    this._speed = speed;
    this._clearScheduled();
    this._publishState();
    this._schedule();
    return this.getState();
  }

  /**
   * Show exactly one available event, then remain paused. Manual steps are
   * intentional navigation and bypass the automatic dwell timer.
   */
  step() {
    this.pause();
    return this._emitNext();
  }

  reset({ startSequence = 1, paused = false } = {}) {
    this._validateSequence(startSequence);
    if (typeof paused !== "boolean") {
      throw new TypeError("paused must be a boolean");
    }
    this._clearScheduled();
    this._pending.clear();
    this._nextSequence = startSequence;
    this._lastSequence = startSequence - 1;
    this._lastEmittedAt = null;
    this._sourceComplete = false;
    this._paused = paused;
    this._publishState();
    return this.getState();
  }

  getState() {
    return {
      paused: this._paused,
      live: !this._sourceComplete,
      sourceComplete: this._sourceComplete,
      drained: this._sourceComplete && this._pending.size === 0,
      pending: this._pending.size,
      waitingForSequence:
        this._pending.size > 0 && !this._pending.has(this._nextSequence),
      nextSequence: this._nextSequence,
      lastSequence: this._lastSequence,
      speed: this._speed,
      dwellMs: this._effectiveDwell(),
    };
  }
}
