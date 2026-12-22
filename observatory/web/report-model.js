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
// Keep v1 processing states separate from evaluation decisions. Only a
// matching activation record proves that the candidate actually took over.
export function evaluationOutcome(e) {
  if (e.status !== "complete") return null;
  if (e.promoted)
    return {
      key: "promoted",
      label: ruleEra(e) === "reassessed" ? "Promoted on review" : "Promoted",
    };
  switch (e.decision) {
    case "retained":
      return { key: "retained", label: "Previous checkpoint retained" };
    case "pending":
      return { key: "pending", label: "Decision pending" };
    case "queued":
      return { key: "pending", label: "Switch queued" };
    case "promoted":
      return { key: "pending", label: "Awaiting activation record" };
    case "none": {
      const prior = e.day === "2026-12-20" && ruleEra(e) === "historical";
      return {
        key: "inconclusive",
        label: prior ? "Originally inconclusive" : "Inconclusive",
        description: prior
          ? "Originally inconclusive"
          : "Inconclusive — previous checkpoint retained",
      };
    }
    default:
      return null;
  }
}
export const promotionRule = Object.freeze({
  replays: 32,
  pairs: 16,
  minPairs: 14,
  winPct: 60,
  gainPct: 5,
});
export function criteria(v) {
  const rule = promotionRule;
  const wins = rate(v);
  return [
    [
      "All " + rule.replays + " games pass replay checks",
      v?.replays == null ? null : v.replays === rule.replays,
    ],
    [
      "At least " +
        rule.minPairs +
        " of " +
        rule.pairs +
        " pairs have complete outcomes",
      v.completed == null ? null : v.completed >= rule.minPairs,
    ],
    [
      "The candidate wins at least " +
        rule.winPct +
        "% of complete pairs, counting ties in the denominator",
      wins == null ? null : wins >= rule.winPct,
    ],
    [
      "Average survival increases by at least " +
        rule.gainPct +
        "% on those pairs",
      v.gainPct == null ? null : v.gainPct >= rule.gainPct,
    ],
    [
      "The candidate reaches 48 hours at least as often as the previous model",
      v.baselineFinishes == null || v.candidateFinishes == null
        ? null
        : v.candidateFinishes >= v.baselineFinishes,
    ],
  ];
}
// Describe only measured shortfalls. A failed threshold never creates a
// decision, and historical comparisons keep the rules they were run under.
export function outcomeReason(e) {
  const result = evaluationOutcome(e);
  if (
    !["inconclusive", "retained"].includes(result?.key) ||
    ruleEra(e) === "historical"
  )
    return "";
  const { replays, pairs, minPairs, winPct, gainPct } = promotionRule;
  const reasons = [];
  if (e.completed != null && e.completed < minPairs) {
    reasons.push(
      e.completed +
        " of " +
        pairs +
        " pairs finished (minimum " +
        minPairs +
        ").",
    );
  }
  if (e.gainPct != null && e.gainPct < gainPct) {
    const amount = Number(Math.abs(e.gainPct).toFixed(2));
    const delta = amount === 0 ? "by less than 0.01%" : "by " + amount + "%";
    const change =
      e.gainPct === 0
        ? "was unchanged"
        : e.gainPct < 0
          ? "fell " + delta
          : amount >= gainPct
            ? "rose by less than " + gainPct + "%"
            : "rose " + delta;
    reasons.push(
      "Average survival " +
        change +
        ". Promotion required a gain of at least " +
        gainPct +
        "%.",
    );
  }
  if (e.replays != null && e.replays < replays)
    reasons.push(e.replays + " of " + replays + " games passed replay checks.");
  const wins = rate(e);
  if (wins != null && wins < winPct)
    reasons.push(
      "The candidate won fewer than " + winPct + "% of complete pairs.",
    );
  if (
    e.candidateFinishes != null &&
    e.baselineFinishes != null &&
    e.candidateFinishes < e.baselineFinishes
  )
    reasons.push("The candidate had fewer 48-hour finishes.");
  return reasons.join(" ");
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
      .filter((e) => e.status === "complete")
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
  return rows.filter((r) => {
    if (type !== "all" && r.type !== type) return false;
    if (day !== "all" && r.day !== day) return false;
    // Progress is independent of outcome. A processed comparison can still
    // be inconclusive, and pending activations must not appear as promotions.
    if (status === "all") return true;
    if (status === "done") return isDone(r.status);
    if (status === "active") return isOngoing(r.status);
    if (status === "other") return !isDone(r.status) && !isOngoing(r.status);
    if (["inconclusive", "retained", "pending", "promoted"].includes(status))
      return r.type === "evaluations" && evaluationOutcome(r)?.key === status;
    return status === r.status;
  });
}
