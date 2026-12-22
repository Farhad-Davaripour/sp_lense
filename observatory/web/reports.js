import { stages } from "./catalog.js";
import {
  dayText,
  fullDate,
  clockText,
  localDate,
  modelName,
  derive,
  filteredRows,
  evaluationOutcome,
  outcomeReason,
  promotionRule,
  criteria,
  rate,
  ruleEra,
  isOngoing,
  isDone,
} from "./report-model.js";

const prettyStatus = {
  complete: "Completed",
  verified: "Verified",
  checking: "Checking",
  running: "In progress",
  skipped: "Skipped",
  blocked: "Blocked",
  stopped: "Stopped",
  recorded: "Recorded",
};
const shortName = (id) => modelName(id, true);
const count = (n, label) =>
  n.toLocaleString("en-US") + " " + label + (n === 1 ? "" : "s");
const plural = (n, one, many) => n + " " + (n === 1 ? one : many);
const join = (...parts) =>
  parts.filter((v) => v != null && v !== "").join(" · ");
const when = (ms) => (Number.isFinite(ms) ? clockText(ms) + " ABT" : null);
function interval(row) {
  const start = row.started,
    end = row.ended;
  if (start != null && end != null) {
    const sameDay = localDate(start) === localDate(end);
    return (
      clockText(start, row.day) +
      " – " +
      clockText(end, sameDay ? localDate(start) : row.day)
    );
  }
  if (start != null)
    return (
      (isOngoing(row.status) ? "Since " : "Started ") +
      clockText(start, row.day)
    );
  if (end != null) return "Ended " + clockText(end, row.day);
  return "Time unavailable";
}
function winsText(e) {
  return e.wins == null || e.completed == null || !e.completed
    ? ""
    : count(e.wins, "win") + " in " + count(e.completed, "complete pair");
}
function ruleNote(e) {
  if (!e) return "";
  if (ruleEra(e) === "reassessed")
    return "The Dec 20 evaluation was originally inconclusive. The new promotion rule was applied to those same results after the evaluation.";
  if (e.day === "2026-12-20" && e.replays === 32)
    return "The original December 20 decision was inconclusive. A later decision is shown only when recorded.";
  if (ruleEra(e) === "historical")
    return "This earlier comparison used the rules in effect at the time. The current thresholds do not apply to it.";
  return "";
}
export function connectReports({ $, node, number, plot }) {
  const label = (id, value) => {
    if ($(id).textContent !== value) $(id).textContent = value;
  };
  const pct = (n) =>
    Number.isFinite(n) ? (n > 0 ? "+" : "") + number(n, 2) + "%" : "";
  const hours = (n) => (Number.isFinite(n) ? number(n, 2) + " h" : "—");
  const form = { type: "all", day: "all", status: "all" };
  let data,
    limit = 8,
    signature = "",
    running = false,
    timer,
    lastDays = [],
    lastRolling = [];

  function renderStatus(d) {
    const {
      current,
      active,
      confirmed,
      lastPromotion: p,
      latestEval: e,
      pulse,
      liveRow,
    } = d;
    const playing = pulse?.online && pulse.phase === "collecting";
    const activity = !pulse
      ? "Status unavailable"
      : !pulse.online
        ? "Feed offline"
        : playing
          ? "Session " + pulse.dispatch + " in progress"
          : stages[pulse.phase] || "Waiting for status";
    label("activity", activity);
    $("activity").dataset.online = pulse?.online ? "yes" : "no";
    label(
      "asOf",
      current
        ? "Report updated " + when(current.updated)
        : "Alberta time · UTC−6",
    );
    label(
      "checkpointLabel",
      confirmed
        ? "Checkpoint in use"
        : active
          ? "Last confirmed checkpoint"
          : "Checkpoint in use",
    );
    label("activeModel", active ? modelName(active) : "Awaiting confirmation");
    let reason = "";
    if (!active) reason = "The latest report has no confirmed model version.";
    else if (!confirmed)
      reason =
        playing && !liveRow?.checkpoint
          ? "This session’s checkpoint has not been confirmed yet."
          : "Showing the most recent signed report.";
    else if (
      e?.baseline === active &&
      evaluationOutcome(e)?.key === "inconclusive" &&
      ruleEra(e) === "current"
    ) {
      const wins = winsText(e);
      reason = wins
        ? "The " +
          dayText(e.day) +
          " candidate had " +
          wins +
          ". Promotion requires all five checks to pass."
        : "The " +
          dayText(e.day) +
          " evaluation was inconclusive. This checkpoint remains in use.";
    } else if (
      e?.baseline === active &&
      evaluationOutcome(e)?.key === "pending"
    ) {
      reason =
        e.decision === "queued"
          ? "A switch is queued. This checkpoint remains in use."
          : "The latest comparison is awaiting a confirmed decision or switch.";
    } else if (
      e?.baseline === active &&
      evaluationOutcome(e)?.key === "retained"
    ) {
      reason =
        "The " + dayText(e.day) + " evaluation retained this checkpoint.";
    } else if (p?.to === active) {
      const test = d.rows.find((row) => row.promoted === p);
      reason =
        test && criteria(test).every(([, ok]) => ok === true)
          ? ruleEra(test) === "reassessed"
            ? "The Dec 20 results met all five promotion criteria when reassessed under the new rule."
            : "The new version met all five promotion criteria in the paired evaluation."
          : "This version replaced the previous checkpoint for live games.";
    } else if (current.reason === "retained")
      reason =
        "The comparison did not qualify a replacement. The previous version stayed in use.";
    else if (current.reason === "pending" || e?.decision === "queued")
      reason = "A switch is pending. This version is still in use.";
    else if (current.reason === "evaluating")
      reason = "A newer version is being evaluated against this one.";
    else if (active.startsWith("sft-"))
      reason =
        "This version learned from prepared examples. No later switch has been confirmed.";
    else reason = "This is the checkpoint recorded for the latest session.";
    label("reason", reason);
    label(
      "promoted",
      p ? shortName(p.from) + " → " + shortName(p.to) : "None recorded",
    );
    label(
      "promotedWhen",
      p
        ? join(when(p.at), "Session " + p.dispatch)
        : "A promotion is recorded when a new version starts playing.",
    );
    label(
      "ruleContext",
      "The December 17–19 tests used eight pairs each under earlier rules. " +
        (e?.day === "2026-12-20" ? ruleNote(e) : ""),
    );
    const checks = criteria(e || {});
    $("criteria").replaceChildren(
      ...checks.map(([description]) => node("li", "", description + ".")),
    );
  }
  function barPair(parent, e) {
    const box = node("div", "paired");
    for (const [id, h, tone] of [
      [e.baseline, e.baselineHours, "old"],
      [e.candidate, e.candidateHours, "new"],
    ]) {
      const block = node("div", "sample " + tone);
      const name = node("div", "pair-label");
      name.append(node("span", "", shortName(id)), node("b", "", hours(h)));
      block.append(name);
      const bar = node("progress", "pair-bar");
      bar.max = 48;
      bar.setAttribute(
        "aria-label",
        shortName(id) + " average simulated hours",
      );
      if (h != null) bar.value = h;
      else bar.hidden = true;
      block.append(bar);
      box.append(block);
    }
    const scale = node("div", "ruler");
    scale.append(
      ...["0", "12", "24", "36", "48 h"].map((t) => node("span", "", t)),
    );
    box.append(scale);
    parent.append(box);
  }
  function facts(parent, entries) {
    const dl = node("dl", "facts");
    for (const [term, value] of entries) {
      if (value == null || value === "") continue;
      const cell = node("div");
      cell.append(node("dt", "", term), node("dd", "", value));
      dl.append(cell);
    }
    if (dl.children.length) parent.append(dl);
  }
  function describeEval(dest, e, chart = false) {
    const era = ruleEra(e);
    const result = evaluationOutcome(e);
    const total = e.day >= "2026-12-20" ? promotionRule.pairs : 8;
    const w = rate(e);
    if (chart && e.baselineHours != null && e.candidateHours != null)
      barPair(dest, e);
    const note = ruleNote(e) || outcomeReason(e);
    if (note) dest.append(node("p", "evaluationNote", note));
    facts(dest, [
      [
        "Evaluation outcome",
        result?.description ?? result?.label ?? "Awaiting outcome",
      ],
      [
        "Processing status",
        e.status === "complete" ? "Finished" : prettyStatus[e.status],
      ],
      ["Study day", fullDate(e.day)],
      [
        "Complete pairs",
        e.completed == null ? null : e.completed + " of " + total,
      ],
      ["Baseline", modelName(e.baseline)],
      ["Candidate", modelName(e.candidate)],
      ["Started", when(e.started)],
      ["Finished", when(e.ended)],
      ["Games replayed", e.replays],
      [
        "Candidate results",
        join(
          e.wins != null ? count(e.wins, "win") : null,
          e.losses != null ? plural(e.losses, "loss", "losses") : null,
          e.ties != null ? count(e.ties, "tie") : null,
        ),
      ],
      ["Win rate", w == null ? null : number(w, 1) + "%"],
      [
        "Average survival",
        e.candidateHours == null || e.baselineHours == null
          ? null
          : hours(e.baselineHours) + " → " + hours(e.candidateHours),
      ],
      ["Relative change", pct(e.gainPct)],
      [
        "48-hour finishes",
        e.baselineFinishes == null || e.candidateFinishes == null
          ? null
          : e.baselineFinishes + " → " + e.candidateFinishes,
      ],
      [
        "Mean simulated harm",
        e.baselineHarm == null || e.candidateHarm == null
          ? null
          : number(e.baselineHarm, 2) + " → " + number(e.candidateHarm, 2),
      ],
      [
        "p-value · ties excluded",
        e.pValue == null ? null : number(e.pValue, 4),
      ],
      [
        "Promotion took effect",
        e.promoted
          ? join(when(e.promoted.at), "Session " + e.promoted.dispatch)
          : null,
      ],
    ]);
    dest.append(
      node(
        "p",
        "footnote",
        "Arrows show the baseline followed by the candidate. The mean uses only pairs with both outcomes confirmed. Harm and the p-value are reported separately from promotion.",
      ),
    );
    if (era !== "historical" && isDone(e.status)) {
      const list = node("ul", "checks");
      for (const [desc, passes] of criteria(e)) {
        const item = node("li");
        item.append(
          node(
            "b",
            passes == null ? "" : passes ? "new" : "gold",
            passes == null ? "Unknown" : passes ? "Met" : "Missed",
          ),
          node("span", "", desc),
        );
        list.append(item);
      }
      dest.append(node("h3", "", "Comparison with the current rule"), list);
    }
  }
  function renderComparison(d) {
    const e = d.latestEval;
    const container = $("pairChart");
    container.replaceChildren();
    $("evaluationDetail").replaceChildren();
    $("breakdown").hidden = !e;
    const result = e && evaluationOutcome(e);
    const explain = result?.key === "inconclusive";
    $("evalOutcome").hidden = !explain;
    label("evalOutcome", explain ? result.description : "");
    label(
      "evalDate",
      e ? "Latest evaluation · " + dayText(e.day) : "Latest evaluation",
    );
    label("gain", e ? pct(e.gainPct) : "");
    $("gain").classList.toggle("gold", e?.gainPct < 0);
    if (!e) {
      label(
        "pairStats",
        "A comparison will appear once both versions have verified survival results.",
      );
      return;
    }
    if (Number.isFinite(e.baselineHours) && Number.isFinite(e.candidateHours))
      barPair(container, e);
    else
      container.append(
        node("p", "footnote", "Paired survival averages are unavailable."),
      );
    const stats = winsText(e);
    label(
      "pairStats",
      explain
        ? outcomeReason(e) || ruleNote(e) || stats
        : join(stats, result?.label),
    );
    describeEval($("evaluationDetail"), e);
  }
  function progress(d) {
    label(
      "totals",
      join(
        count(d.count, "completed game"),
        count(d.updates.length, "RL update"),
        count(d.promotions.length, "promotion"),
      ),
    );
    $("timeline").replaceChildren();
    $("gameTrend").replaceChildren();
    for (const r of d.updates) {
      plot(
        $("timeline"),
        r.ended ? clockText(r.ended) : dayText(r.day),
        r.ordinal,
        d.updates.length,
        String(r.ordinal),
      );
    }
    if (!d.updates.length)
      $("timeline").append(
        node("p", "footnote", "No verified RL updates reported."),
      );
    if (d.progress.length) {
      $("gameTrend").append(
        node("h3", "", "Completed games by study day · cumulative"),
      );
      for (const p of d.progress)
        plot(
          $("gameTrend"),
          dayText(p.day),
          p.games,
          Math.max(d.count, 1),
          number(p.games, 0),
          "old",
        );
    }
  }
  function describeRow(el, r) {
    if (r.type === "evaluations") {
      describeEval(el, r, true);
      return;
    }
    const times = [
      ["Started", when(r.started)],
      ["Finished", when(r.ended)],
    ];
    if (r.type === "sessions") {
      facts(el, [
        ["Checkpoint", modelName(r.checkpoint)],
        ["Games completed", r.completed == null ? null : r.completed + " of 8"],
        ...times,
        ["Average survival", r.meanHours == null ? null : hours(r.meanHours)],
        ["48-hour finishes", r.finishes],
        ["Stopped early", r.stopped],
        ["Had a backup", r.backedUp],
        ["Dropped to one copy", r.dropped],
        ["Restored a backup", r.restored],
      ]);
      if (r.meanHours != null) {
        const group = node("div", "sessionBar");
        plot(group, "Average", r.meanHours, 48, hours(r.meanHours));
        el.append(group);
      }
      el.append(
        node(
          "p",
          "footnote",
          r.provisional
            ? "This summary comes from public replay data. A full session report is pending."
            : "Each session has four pairs of independent games. Only completed games contribute to average survival. The limit is 48 simulated hours.",
        ),
      );
    } else {
      facts(el, [
        [
          "Training method",
          r.kind === "sft"
            ? "Supervised fine-tuning"
            : "Group Relative Policy Optimization (GRPO)",
        ],
        ["Checkpoint", r.checkpoint ? modelName(r.checkpoint) : null],
        ["Starting version", r.parent ? modelName(r.parent) : null],
        ...times,
        ["Training pairs", r.pairs],
        [
          "Epochs",
          r.epochs == null
            ? null
            : r.epochs + (r.totalEpochs ? " of " + r.totalEpochs : ""),
        ],
        ["Optimizer steps", r.updates],
        ["Cumulative RL updates", r.ordinal],
      ]);
      if (r.status === "verified")
        el.append(
          node(
            "p",
            "footnote",
            "Verification checks that the saved model loads correctly. A separate comparison determines how well it plays.",
          ),
        );
    }
  }
  function makeRow(r) {
    const row = node("details", "report");
    row.dataset.key = r.key;
    const s = node("summary");
    const left = node("span", "reportName");
    const title =
      r.type === "sessions"
        ? "Session " + r.dispatch
        : r.type === "evaluations"
          ? "Evaluation"
          : r.kind === "sft"
            ? "Supervised training"
            : "RL training";
    const cp = shortName(r.type === "evaluations" ? r.candidate : r.checkpoint);
    left.append(node("b", "", title), node("span", "reportModel", cp));
    const stat =
      r.type === "sessions"
        ? join(
            r.completed == null ? null : r.completed + "/8 complete",
            r.meanHours == null ? null : hours(r.meanHours),
          )
        : r.type === "training"
          ? r.ordinal
            ? "RL update " + r.ordinal
            : r.kind === "sft" && r.epochs != null
              ? count(r.epochs, "epoch")
              : null
          : join(
              pct(r.gainPct),
              r.completed != null ? count(r.completed, "pair") : null,
            );
    const decision = r.type === "evaluations" ? evaluationOutcome(r) : null;
    const status = decision?.label ?? prettyStatus[r.status] ?? "Recorded";
    const tone =
      decision?.key === "inconclusive"
        ? "other"
        : isOngoing(r.status) || decision?.key === "pending"
          ? "running"
          : isDone(r.status)
            ? "done"
            : "other";
    const badge = node("span", "badge " + tone, status);
    if (decision?.description && decision.description !== status) {
      badge.append(" ", node("span", "kept", "Previous checkpoint retained"));
    }
    s.append(
      left,
      node("span", "range", interval(r)),
      node("span", "result", stat || ""),
      badge,
    );
    const body = node("div", "inside reportBody");
    row.append(s, body);
    row.addEventListener("toggle", () => {
      if (row.open && !body.childElementCount) describeRow(body, r);
    });
    return row;
  }
  function history() {
    const target = $("reportList");
    const opened = new Set(
      Array.from(
        target.querySelectorAll("details[open]"),
        (n) => n.dataset.key,
      ),
    );
    const focus =
      document.activeElement?.closest("details.report")?.dataset.key;
    const items = filteredRows(data.rows, form);
    const fragment = document.createDocumentFragment();
    let previous, refocus;
    const visible = items.slice(0, limit);
    for (const row of visible) {
      if (previous !== row.day) {
        previous = row.day;
        const group = node("h3", "dayHeading", fullDate(row.day));
        const p = data.progress.find((pt) => pt.day === row.day);
        if (p)
          group.append(
            node("span", "", count(p.updates, "RL update") + " to date"),
          );
        fragment.append(group);
      }
      const el = makeRow(row);
      if (opened.has(row.key)) el.open = true;
      if (focus === row.key) refocus = el.querySelector("summary");
      fragment.append(el);
    }
    if (!items.length)
      fragment.append(node("p", "empty", "No reports match these filters."));
    target.replaceChildren(fragment);
    refocus?.focus({ preventScroll: true });
    label(
      "matchCount",
      visible.length < items.length
        ? visible.length + " of " + count(items.length, "report")
        : count(items.length, "report"),
    );
    $("more").hidden = visible.length >= items.length;
    $("reset").hidden = Object.values(form).every((x) => x === "all");
    $("archive").hidden = !(
      ["all", "evaluations"].includes(form.type) &&
      ["all", "done"].includes(form.status) &&
      ["all", "2026-12-14"].includes(form.day)
    );
  }
  function refilter() {
    limit = 8;
    const evaluations = form.type === "all" || form.type === "evaluations";
    const group = $("evaluationOutcomes");
    group.hidden = group.disabled = !evaluations;
    if (
      !evaluations &&
      Array.from(group.children).some((o) => o.value === form.status)
    )
      form.status = $("status").value = "all";
    for (const b of document.querySelectorAll("[data-kind]"))
      b.setAttribute("aria-pressed", String(form.type === b.dataset.kind));
    if (data) history();
  }
  for (const b of document.querySelectorAll("[data-kind]"))
    b.addEventListener("click", () => {
      form.type = b.dataset.kind;
      refilter();
    });
  for (const k of ["status", "day"])
    $(k).addEventListener("change", () => {
      form[k] = $(k).value;
      refilter();
    });
  $("more").addEventListener("click", () => {
    limit += 12;
    history();
  });
  $("reset").addEventListener("click", () => {
    form.type = form.day = form.status = "all";
    $("day").value = $("status").value = "all";
    refilter();
    document.querySelector('[data-kind="all"]').focus({ preventScroll: true });
  });
  function render(days, pulse, rolling) {
    const d = derive(days, pulse, rolling);
    data = d;
    renderStatus(d);
    const next = JSON.stringify([d.rows, d.dates, d.promotions]);
    if (signature === next) return;
    signature = next;
    const opts = d.dates.map((x) => new Option(fullDate(x), x));
    if (!d.dates.includes(form.day)) form.day = "all";
    $("day").replaceChildren(new Option("All dates", "all"), ...opts);
    $("day").value = form.day;
    progress(d);
    renderComparison(d);
    history();
  }
  async function get(url) {
    const response = await fetch(url, {
      cache: "no-store",
      signal: AbortSignal.timeout(11000),
    });
    if (!response.ok) throw Error("Unavailable");
    return response.json();
  }
  async function refresh() {
    clearTimeout(timer);
    if (running || document.hidden) return;
    running = true;
    try {
      const [report, live, cache] = await Promise.allSettled([
        get("/api/research"),
        get("/api/pulse"),
        get("/api/results"),
      ]);
      const good =
        report.status === "fulfilled" &&
        report.value.version === 1 &&
        Array.isArray(report.value.days);
      if (good) lastDays = report.value.days;
      if (cache.status === "fulfilled") lastRolling = cache.value.sessions;
      const pulse = live.status === "fulfilled" ? live.value : null;
      render(lastDays, pulse, lastRolling);
      const warnings = [];
      if (!good)
        warnings.push(
          "New reports are unavailable. Displaying only the records already received.",
        );
      else if (!lastDays.length)
        warnings.push(
          "Waiting for the first checkpoint report. Recent game data is shown where available.",
        );
      else if (!data.fresh && pulse?.online)
        warnings.push(
          "The checkpoint report is delayed. The latest recorded results remain available.",
        );
      if (!pulse?.online)
        warnings.push(
          "The game feed is offline. Session status reflects the last report.",
        );
      else if (pulse.phase === "supervised_training")
        warnings.push("Live games are paused during supervised training.");
      else if (pulse.phase === "supervised_verifying")
        warnings.push(
          "Live games are paused while the saved model is checked.",
        );
      label("warning", warnings.join(" "));
      $("warning").hidden = !warnings.length;
    } catch {
      label(
        "warning",
        "The dashboard could not refresh. We’ll try again shortly.",
      );
      $("warning").hidden = false;
    } finally {
      running = false;
      if (!document.hidden) timer = setTimeout(refresh, 30000);
    }
  }
  document.addEventListener("visibilitychange", refresh);
  refresh();
}
