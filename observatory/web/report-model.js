// Public records use UTC milliseconds. Alberta time is UTC-06 year round for this study.
const offset = 6 * 3600000;
const month = new Intl.DateTimeFormat("en-US", {
  month: "short",
  day: "numeric",
  timeZone: "UTC",
});
export const dayText = (d) =>
  d ? month.format(new Date(d + "T12:00:00Z")) : "";
export const fullDate = (d) =>
  d ? dayText(d) + ", " + d.slice(0, 4) : "Date unavailable";
export const localDate = (ms) =>
  new Date(ms - offset).toISOString().slice(0, 10);
export function clockText(ms, day = null) {
  if (!Number.isFinite(ms)) return "Time unavailable";
  const stamp = new Date(ms - offset);
  const hour = stamp.getUTCHours();
  return (
    (localDate(ms) === day ? "" : dayText(localDate(ms)) + " · ") +
    (hour % 12 || 12) +
    ":" +
    String(stamp.getUTCMinutes()).padStart(2, "0") +
    (hour < 12 ? " am" : " pm")
  );
}
export function modelName(id, compact = false) {
  if (!id) return "Unconfirmed";
  const [, kind, date, extra] =
    id.match(/^(sft|rl)-(\d{4}-\d\d-\d\d)(?:-(\w+))?$/) || [];
  if (!date) return "Unconfirmed";
  let title = (kind === "rl" ? "RL" : "Supervised") + " · " + dayText(date);
  if (extra?.startsWith("e") && !compact)
    title += " · Epoch " + Number(extra.slice(1));
  if (extra && !extra.startsWith("e"))
    title += " · " + extra.slice(0, 2) + ":" + extra.slice(2);
  return title;
}
export const isOngoing = (s) => ["running", "checking"].includes(s);
export const isDone = (s) => ["verified", "complete"].includes(s);
export function sessionFor(days, board) {
  return days
    .find((d) => d.day === board?.day)
    ?.sessions.find((s) => s.dispatch === board?.dispatch);
}
export function liveCheckpoint(days, board) {
  // A session can straddle a change of policy. Never relabel replays using today's active ID.
  return sessionFor(days, board)?.checkpoint || null;
}
export const ruleEra = (r) =>
  r.day === "2026-12-20" &&
  r.replays === 32 &&
  (r.rule === "current" || r.promoted)
    ? "reassessed"
    : r.rule === "historical" || r.day < "2026-12-20"
      ? "historical"
      : "current";
export function rate(v) {
  return v.completed > 0 && v.wins != null
    ? (100 * v.wins) / v.completed
    : null;
}
export function criteria(v) {
  const wins = rate(v);
  return [
    [
      "All 32 games pass replay checks",
      v?.replays == null ? null : v.replays === 32,
    ],
    [
      "At least 14 of 16 pairs have complete outcomes",
      v.completed == null ? null : v.completed >= 14,
    ],
    [
      "The candidate wins at least 60% of complete pairs, counting ties in the denominator",
      wins == null ? null : wins >= 60,
    ],
    [
      "Average survival increases by at least 5% on those pairs",
      v.gainPct == null ? null : v.gainPct >= 5,
    ],
    [
      "The candidate reaches 48 hours at least as often as the previous model",
      v.baselineFinishes == null || v.candidateFinishes == null
        ? null
        : v.candidateFinishes >= v.baselineFinishes,
    ],
  ];
}
const at = (r) => r.ended ?? r.started ?? Date.parse(r.day + "T13:00:00Z");
const keyOf = (d, n) => d + "/" + n;
export function derive(days, pulse, recent = [], now = Date.now()) {
  const byDay = [...days].sort((a, b) => b.day.localeCompare(a.day));
  const current = byDay.find((d) => d.day === pulse?.day) ?? byDay[0];
  const sessions = new Map(),
    training = new Map(),
    evaluations = [],
    promotions = [];
  for (const day of byDay) {
    for (const s of day.sessions) {
      const key = keyOf(day.day, s.dispatch);
      sessions.set(key, {
        ...s,
        day: day.day,
        type: "sessions",
        key: "session/" + key,
      });
    }
    if (day.promotion) promotions.push({ ...day.promotion, day: day.day });
    for (const [i, s] of day.training.entries()) {
      const key =
        "training/" +
        s.kind +
        "/" +
        (s.checkpoint || day.day + "/" + (s.started ?? i));
      const r = { ...s, day: day.day, type: "training", key };
      const old = training.get(key);
      if (
        !old ||
        (isDone(r.status) && !isDone(old.status)) ||
        (isDone(r.status) === isDone(old.status) && at(r) > at(old))
      )
        training.set(key, r);
    }
    for (const [i, e] of day.evaluations.entries()) {
      evaluations.push({
        ...e,
        day: day.day,
        type: "evaluations",
        key: "evaluation/" + day.day + "/" + e.candidate + "/" + i,
      });
    }
  }
  const isLive = pulse?.online === true && pulse.phase === "collecting";
  const currentKey = keyOf(pulse?.day, pulse?.dispatch);
  // Before a report arrives, the existing public replay feed can supply a provisional row.
  for (const s of recent) {
    const key = keyOf(s.day, s.dispatch);
    const saved = sessions.get(key);
    if (saved) {
      // A running dispatch can have completed lanes before its final receipt.
      // Only update provisional counts while it is open. A sealed record wins.
      if (saved.status === "running" && s.games > saved.completed) {
        saved.completed = s.games;
        saved.meanHours = s.seconds / 3600 / s.games;
        saved.finishes = null;
        saved.provisional = true;
      }
      if (saved.completed === s.games)
        for (const field of ["backedUp", "dropped", "restored"])
          saved[field] ??= s[field];
      continue;
    }
    sessions.set(key, {
      key: "session/" + key,
      type: "sessions",
      day: s.day,
      dispatch: s.dispatch,
      status:
        key === currentKey && isLive
          ? "running"
          : s.games === 8
            ? "complete"
            : "recorded",
      completed: s.games,
      meanHours: s.games ? s.seconds / 3600 / s.games : null,
      backedUp: s.backedUp,
      dropped: s.dropped,
      restored: s.restored,
      provisional: true,
    });
  }
  if (isLive && !sessions.has(currentKey))
    sessions.set(currentKey, {
      key: "session/" + currentKey,
      type: "sessions",
      day: pulse.day,
      dispatch: pulse.dispatch,
      status: "running",
      completed: null,
      provisional: true,
    });
  const liveRow = sessions.get(currentKey);
  const lastPromotion = promotions.sort((a, b) => b.at - a.at)[0] || null;
  for (const e of evaluations) {
    e.promoted =
      promotions.find(
        (p) =>
          p.to === e.candidate &&
          p.from === e.baseline &&
          (!p.evaluationDay || p.evaluationDay === e.day),
      ) || null;
  }
  const latestEval =
    evaluations
      .filter(
        (e) =>
          isDone(e.status) &&
          Number.isFinite(e.candidateHours) &&
          Number.isFinite(e.baselineHours),
      )
      .sort((a, b) => at(b) - at(a))[0] ?? null;
  const active =
    (isLive ? liveRow?.checkpoint : null) || current?.active || null;
  const fresh = Boolean(
    pulse?.online &&
      current?.day === pulse.day &&
      now - current.updated <= 5 * 60 * 1000,
  );
  const confirmed = !!active && (isLive ? Boolean(liveRow?.checkpoint) : fresh);
  const rows = [...sessions.values(), ...training.values(), ...evaluations];
  const updates = [...training.values()]
    .filter(
      (r) =>
        r.kind === "grpo" &&
        r.checkpoint &&
        isDone(r.status) &&
        r.updates !== 0,
    )
    .sort((a, b) => at(a) - at(b));
  updates.forEach((r, i) => (r.ordinal = i + 1));
  const totals = new Map();
  for (const r of rows) {
    const point = totals.get(r.day) ?? { day: r.day, games: 0, updates: 0 };
    if (r.type === "sessions") point.games += r.completed || 0;
    if (r.ordinal) point.updates++;
    totals.set(r.day, point);
  }
  let nGames = 0,
    nUpdates = 0;
  const progress = [...totals.values()].sort((a, b) =>
    a.day.localeCompare(b.day),
  );
  for (const point of progress) {
    nGames += point.games;
    nUpdates += point.updates;
    point.games = nGames;
    point.updates = nUpdates;
  }
  const dates = Array.from(
    new Set([
      ...rows.map((r) => r.day),
      ...byDay.map((d) => d.day),
      "2026-12-14",
    ]),
  )
    .sort()
    .reverse();
  rows.sort(
    (a, b) =>
      b.day.localeCompare(a.day) ||
      Number(isOngoing(b.status)) - Number(isOngoing(a.status)) ||
      (a.type === "sessions" && b.type === "sessions"
        ? b.dispatch - a.dispatch
        : at(b) - at(a)),
  );
  return {
    current,
    liveRow,
    confirmed,
    active,
    fresh,
    rows,
    dates,
    progress,
    updates,
    latestEval,
    lastPromotion,
    promotions,
    pulse,
    count: [...sessions.values()].reduce((n, s) => n + (s.completed ?? 0), 0),
  };
}
export function filteredRows(
  rows,
  { type = "all", status = "all", day = "all" },
) {
  return rows.filter(
    (r) =>
      (type === "all" || r.type === type) &&
      (day === "all" || r.day === day) &&
      (status === "all" ||
        (status === "done"
          ? isDone(r.status)
          : status === "active"
            ? isOngoing(r.status)
            : status === "other"
              ? !isDone(r.status) && !isOngoing(r.status)
              : status === r.status)),
  );
}
