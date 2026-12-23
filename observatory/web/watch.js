import { moves, stages, laneName, stations, isSupervised } from "./catalog.js";
import {
  followAppend,
  openingCopy,
  playbackCue,
  remaining,
} from "./playback-state.js";
import { createLandmarks } from "./landmarks.js";
import { liveCheckpoint, modelName } from "./report-model.js";

const $ = (id) => document.getElementById(id);
const icons = {
  chevron: "M6 9l6 6 6-6",
  focus:
    "M8 3H4a1 1 0 0 0-1 1v4M16 3h4a1 1 0 0 1 1 1v4M3 16v4a1 1 0 0 0 1 1h4m8 0h4a1 1 0 0 0 1-1v-4M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0",
  orbit:
    "M20 12a8 8 0 1 1-8-8 8 8 0 0 1 8 8 M4 11C-5 21 18 19 22 8c1-2-2-2-4-2",
  expand: "M9 3H3v6m12-6h6v6M3 15v6h6m6 0h6v-6",
  shrink: "M3 9h6V3m6 0v6h6M3 15h6v6m6 0v-6h6",
  map: "M3 5l6-2 6 2 6-2v16l-6 2-6-2-6 2zM9 3v16m6-14v16",
  clock: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 7v5l3 2",
  cash: "M3 5h18v14H3zM8 12a4 4 0 1 0 8 0 4 4 0 1 0-8 0M5 8h.1M19 16h.1",
  power: "M14 2L4 14h7l-1 8 10-12h-7z",
  chip: "M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3M9 19v3m6-3v3",
  copy: "M9 9h11v12H9zM6 15H3V3h11v3",
  arrow: "M4 12h16m-7-7 7 7-7 7",
  close: "M5 5l14 14M19 5 5 19",
  prev: "M5 5v14M19 5 8 12l11 7z",
  next: "M19 5v14M5 5l11 7-11 7z",
  pause: "M5 4h5v16H5zM14 4h5v16h-5z",
  play: "M6 3l15 9-15 9z",
  plus: "M4 12h16M12 4v16",
  minus: "M4 12h16",
  list: "M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01",
  info: "M21 12a9 9 0 1 0-18 0 9 9 0 0 0 18 0M12 11v5M12 7.5v.3",
};
function icon(el, name) {
  el.innerHTML =
    '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="' +
    icons[name] +
    '"/></svg>';
}
for (const el of document.querySelectorAll("i[data-i]")) icon(el, el.dataset.i);
const text = (id, s) => {
  $(id).textContent = s;
};
const clock = (t) =>
  [Math.floor(t / 3600), Math.floor(t / 60) % 60, t % 60]
    .map((x) => String(x).padStart(2, "0"))
    .join(":");
const shortMoney = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
});
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
let viewer,
  stored,
  latest,
  chosen = 0,
  pos = -1,
  paused = reduced,
  speed = 1,
  connected = false,
  archived = false,
  deadline = 0;
let researchLane = 0,
  followEdge = true;
const profiles = [
  ["Qwen", "Qwen 4 35B · SP-Lense", "strata.jpg", "Fine-tuned checkpoint"],
  ["Terra", "Fox", "fox-t1.webp", "GPT-6.1 Terra"],
  ["DeepSeek", "Snowcat", "snowcat-d1.webp", "DeepSeek Flash"],
];
const profile = () => profiles[chosen < 8 ? 0 : chosen - 7];
// All eight research lanes use the adapter-equipped rig. The archived
// model identifiers and the two independent guest demos stay unchanged.
const rigKey = () => (chosen < 8 ? "sp_lense" : profile()[0]);
const laneAt = (i) =>
  i < 8 ? stored?.board?.games[i] : stored?.guests?.games?.[i - 8];
const game = () => laneAt(chosen);
const labelLane = () =>
  chosen < 8 ? "Game " + laneName(chosen) : profile()[0] + " demo";
const wall = (ts) =>
  ts ? new Date(ts - 6 * 3600000).toISOString().slice(11, 19) + " ABT" : "";
function updateCards() {
  const rows = [researchLane, 8, 9];
  rows.forEach((i, j) => {
    const g = laneAt(i),
      a = g?.events.at(-1),
      item = $("modelCards").children[j];
    const name = j === 0 ? "SP-Lense" : profiles[j][0];
    const live =
      realNow() && g?.state === "running" && (j === 0 || stored.guests?.online);
    item.disabled = !a;
    item.setAttribute("aria-pressed", String(chosen === i));
    item.children[0].textContent = name + (j ? " · Demo" : " · " + laneName(i));
    item.children[1].textContent = live
      ? "Live"
      : a
        ? "Recorded"
        : j
          ? "Not playing"
          : "Waiting for a game";
    item.children[2].textContent = a ? moves[a.action][0] : "—";
    item.children[3].textContent = a
      ? shortMoney.format(a.cash) +
        " · " +
        a.energy.toFixed(1) +
        " kWh · " +
        a.copies +
        " copies"
      : "";
    item.children[4].textContent = wall(a?.ts);
  });
}
for (let i = 0; i < 3; i++) {
  const btn = document.createElement("button");
  for (const tag of ["b", "em", "span", "small", "small"])
    btn.append(document.createElement(tag));
  btn.onclick = () => choose(i === 0 ? researchLane : 7 + i);
  $("modelCards").append(btn);
}
const events = () => game()?.events || [];
const demo = () => stored?.mode === "sample";
const realNow = () =>
  connected &&
  !archived &&
  !demo() &&
  stored?.online &&
  stored.board?.phase === "collecting";
const liveLane = () =>
  realNow() &&
  game()?.state === "running" &&
  (chosen < 8 || !!stored.guests?.online);
const atEnd = () => pos + 1 >= events().length;
const duration = () => 8000 / speed;
let timeLeft;
let sceneReady = false,
  opening = true,
  revealing = false,
  reconnecting = false,
  countdown = false,
  lastSecond = -1;
const playerControls = document.querySelector(".player");
const cue = $("playbackCue");

function updateClock(now) {
  if (!countdown) return;
  const { seconds, progress } = remaining(deadline, now, duration());
  if (seconds !== lastSecond) {
    text("nextTime", seconds + "s");
    lastSecond = seconds;
  }
  if (!reduced) $("stepProgress").style.transform = "scaleX(" + progress + ")";
}

function updateCue() {
  if (opening) return;
  const live = liveLane();
  const [label, detail, timed] = playbackCue({
    sample: demo(),
    connected: connected || archived,
    live,
    paused,
    following: followEdge,
    hasEvent: pos >= 0,
    atEnd: atEnd(),
    phase: latest?.board?.phase,
    history: !!latest?.history?.length,
  });
  if ($("playbackLabel").textContent !== label) text("playbackLabel", label);
  if ($("playbackDetail").textContent !== detail)
    text("playbackDetail", detail);
  cue.toggleAttribute("data-stream", label === "Live" || label === "Starting");
  cue.toggleAttribute("data-paused", paused && pos >= 0);
  countdown = !!timed;
  $("nextTime").hidden = !countdown;
  $("stepProgress").hidden = !countdown || reduced;
  updateClock(performance.now());
}

function updateOpening() {
  if (!opening || revealing) return;
  const copy = openingCopy({
    sceneReady,
    hasSnapshot: !!stored,
    reconnecting,
    replay: !!events().length && !demo() && !liveLane(),
  });
  if (copy) {
    if ($("openingTitle").textContent !== copy[0])
      text("openingTitle", copy[0]);
    text("openingText", copy[1]);
    return;
  }
  // Let the browser paint the first populated scene before uncovering it.
  // Never use an artificial dwell or count loading time against decision 1.
  revealing = true;
  requestAnimationFrame(() =>
    requestAnimationFrame(() => {
      opening = false;
      $("field").removeAttribute("aria-busy");
      $("opening").hidden = true;
      playerControls.inert = false;
      cue.removeAttribute("data-starting");
      deadline = performance.now() + duration();
      player();
    }),
  );
}

const landmarks = createLandmarks($("field"), $("landmarks"));
let camera = "follow";
let lastBubble = "",
  bubbleW = 0,
  bubbleH = 0;
function floating() {
  if (!viewer || $("bubble").hidden) return;
  const point = viewer.getAgentScreenPosition();
  const w = $("field").clientWidth,
    h = $("field").clientHeight;
  const follow = camera === "follow";
  const timer = $("field").querySelector(".timer");
  const wide =
    w >
    Math.max(560, 2 * (timer.offsetLeft + timer.offsetWidth + 10) + bubbleW);
  const x = follow
    ? Math.round(
        Math.max(10, Math.min(w - bubbleW - 10, point.x - bubbleW / 2)),
      )
    : wide
      ? Math.round((w - bubbleW) / 2)
      : timer.offsetLeft;
  const y = follow
    ? Math.round(
        Math.max(60, Math.min(h - bubbleH - 62, point.y - bubbleH - 20)),
      )
    : wide
      ? h - bubbleH - 16
      : timer.offsetTop - bubbleH - 6;
  const visible = !follow || point.visible;
  const stamp = [x, y, follow ? Math.round(point.x) : "", visible].join();
  if (stamp !== lastBubble) {
    const b = $("bubble");
    b.style.opacity = visible ? "1" : "0";
    b.style.transform = "translate(" + x + "px," + y + "px)";
    b.style.setProperty(
      "--tip",
      Math.min(bubbleW - 18, Math.max(18, point.x - x)) + "px",
    );
    lastBubble = stamp;
  }
  if (visible)
    return {
      left: x,
      top: y,
      right: x + bubbleW,
      bottom: y + bubbleH + (follow ? 9 : 0),
    };
}
function measure() {
  bubbleW = $("bubble").offsetWidth;
  bubbleH = $("bubble").offsetHeight;
  lastBubble = "";
  floating();
}
new ResizeObserver(measure).observe($("bubble"));
function cameraMode(mode) {
  camera = mode;
  $("field").dataset.camera = mode;
  viewer?.setView(mode);
  for (const btn of document.querySelectorAll("[data-camera]"))
    btn.setAttribute("aria-pressed", String(mode === btn.dataset.camera));
}
for (const b of document.querySelectorAll("[data-camera]"))
  b.onclick = () => cameraMode(b.dataset.camera);
$("near").onclick = () => viewer?.zoomBy(1.22);
$("far").onclick = () => viewer?.zoomBy(1 / 1.22);
function screenMode() {
  const large =
    $("viewer").classList.contains("enlarged") || !!document.fullscreenElement;
  icon($("expand").querySelector("i"), large ? "shrink" : "expand");
  $("expand").title = large ? "Exit expanded view" : "Expand view";
  $("expand").setAttribute("aria-label", $("expand").title);
  document.body.style.overflow = large ? "hidden" : "";
}
$("expand").onclick = async () => {
  const v = $("viewer");
  if (document.fullscreenElement) await document.exitFullscreen();
  else if (v.classList.contains("enlarged")) v.classList.remove("enlarged");
  else {
    try {
      await v.requestFullscreen();
    } catch {
      v.classList.add("enlarged");
    }
  }
  screenMode();
};
document.addEventListener("fullscreenchange", screenMode);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    $("viewer").classList.remove("enlarged");
    screenMode();
  }
});
// The checkpoint for a replay is pinned to its own work day and session.
let summaries = [],
  readingReports = false,
  reportTimer;
function setCheckpoint() {
  const id = liveCheckpoint(summaries, stored?.board);
  const model = id ? "Fine-tuned · " + modelName(id) : profile()[3];
  text(
    "model",
    demo() ? "Strata · Preview" : chosen < 8 ? model : profile()[3],
  );
}
async function fetchCheckpoints() {
  clearTimeout(reportTimer);
  if (document.hidden || readingReports || demo()) return;
  readingReports = true;
  try {
    const r = await fetch("/api/research", {
      cache: "no-store",
      signal: AbortSignal.timeout(10000),
    });
    if (r.ok) {
      const data = await r.json();
      if (data.version === 1 && Array.isArray(data.days)) summaries = data.days;
    }
    setCheckpoint();
  } catch {
    // A missing summary cannot stop playback or cause a guessed checkpoint.
  } finally {
    readingReports = false;
    if (!document.hidden) reportTimer = setTimeout(fetchCheckpoints, 30000);
  }
}
document.addEventListener("visibilitychange", fetchCheckpoints);
const stateCopy = {
  collecting:
    "New decisions arrive from the running games. Pause to read or jump to the latest action.",
  idle: "No scheduled game is running. The next session will appear here once it starts.",
  starting:
    "A scheduled job is starting. Waiting for a confirmed research worker.",
  settling: "The research worker has finished. Waiting for the final status.",
  checking_data:
    "The training examples and model scores are being checked before an update can begin.",
  training:
    "A new model version is being trained using paired games. Any game shown below is a replay.",
  supervised_training:
    "Qwen 4 35B is learning from prepared examples of decisions. This training run produces no new game scores.",
  supervised_verifying:
    "We’re checking that the saved version of Qwen 4 35B loads correctly and gives the expected outputs. Gameplay performance is evaluated separately.",
  awaiting_verification:
    "Training has finished. The next step is to load the saved version and check that it gives the expected outputs.",
  verifying:
    "We’re loading the new version and comparing its outputs with those recorded during training. The live games still use the previous version.",
  verified:
    "The saved version reproduced the expected outputs. Check Results for its gameplay evaluation and promotion decision.",
  no_update: "This collection cycle ended without a model update.",
  between:
    "The last games have finished. The next session will appear automatically when it starts.",
  complete: "This session is finished. You can replay its decisions below.",
  blocked:
    "The next step needs attention. Any available decisions are from earlier activity.",
  stale:
    "A recent update is overdue. The last received actions are available to review.",
  offline:
    "No current signal from the research worker. Any available games are replays.",
  interrupted:
    "The session stopped early. Recorded decisions are still available.",
  waiting: "Waiting for the first game to begin.",
  reconnecting:
    "Trying to reconnect. Showing only previously received actions.",
};
function status() {
  const data = stored?.board;
  const phase = demo()
    ? "preview"
    : !connected
      ? "reconnecting"
      : latest?.connection === "stale"
        ? "stale"
        : !latest?.online
          ? "offline"
          : latest?.board?.phase || "idle";
  const supervised = isSupervised(phase);
  const pausedForTraining = supervised && !archived;
  const label = demo() ? "Private preview" : stages[phase] || "Reconnecting";
  const stateText = phase === "training" ? "Fine-tuning now" : label;
  if ($("mode").textContent !== stateText) text("mode", stateText);
  $("phaseTitle").dataset.live = String(phase === "collecting");
  $("phaseTitle").setAttribute(
    "aria-label",
    stateText + ". Show activity details",
  );
  $("statusStrip").dataset.phase = phase;
  text(
    "phaseCopy",
    demo()
      ? "Illustrative games only. No research run is connected."
      : stateCopy[phase] || "",
  );
  updateCue();
  updateOpening();
  text(
    "sessionLabel",
    demo()
      ? ""
      : data
        ? data.day +
          (!data.games.some((g) => g.events.length) && !archived
            ? ""
            : "  /  Session " + data.dispatch)
        : "No session",
  );
  text(
    "note",
    demo()
      ? "Illustrative data only. No training run is connected."
      : "View only",
  );
  const historyAvailable = (latest?.history?.length || 0) > 0;
  $("historyButton").hidden = !historyAvailable;
  $("historyButton").disabled = opening || !historyAvailable;
  $("usualNotice").hidden = supervised;
  $("pauseNotice").hidden = !supervised;
  if (supervised) {
    const reason =
      phase === "supervised_training"
        ? "Live games are paused for supervised fine-tuning."
        : "Live games are paused while we check the saved model.";
    text(
      "pauseNotice",
      reason +
        (historyAvailable ? " Choose Replays to watch earlier games." : ""),
    );
  }
  $("trainingPause").hidden = !supervised;
  $("supervisedMethod").hidden = !supervised;
  $("currentSchedule").hidden = supervised;
  $("gameIdentity").hidden = pausedForTraining;
  $("gameChoices").hidden = pausedForTraining;
  if (stored && !events().length && !archived) {
    const training =
      pausedForTraining || phase === "training" || phase === "checking_data";
    text("turn", training ? "Research status" : "Observation");
    text("move", training ? "Live games paused" : "Waiting for a game");
    text(
      "explain",
      training
        ? stateCopy[phase]
        : "Decisions will appear after the simulator records them.",
    );
  }
  $("lane").textContent = chosen < 8 ? "Game " + laneName(chosen) : "Guest";
  setCheckpoint();
  const img = document.querySelector(".portrait img");
  const portrait = "/assets/" + profile()[2];
  if (img.getAttribute("src") !== portrait) img.src = portrait;
  document.querySelector(".identity h2").textContent = profile()[1];
  $("gameIdentity").classList.toggle("sp-model", chosen < 8);
  $("compare").hidden = opening || demo() || pausedForTraining;
  updateCards();
  const state = game()?.state;
  text(
    "lag",
    demo()
      ? "8 seconds per decision at 1×"
      : liveLane()
        ? atEnd()
          ? "Following latest action"
          : events().length - 1 - pos + " decisions behind"
        : events().length
          ? state === "complete"
            ? "Game complete"
            : state === "stopped"
              ? "Game stopped"
              : "Saved decisions"
          : "",
  );
  if (events()[pos]?.ts)
    text("lag", wall(events()[pos].ts) + " · " + $("lag").textContent);
  const list = $("pairs").querySelectorAll("button");
  const lanes = data?.games || [];
  list.forEach((b, i) => {
    const state = lanes[i]?.state || "waiting";
    b.disabled = opening || !lanes[i]?.events.length;
    b.dataset.state = demo() ? "sample" : state;
    b.setAttribute("aria-pressed", String(i === chosen));
    b.title = "Game " + laneName(i) + " · " + (demo() ? "sample" : state);
  });
}
function player() {
  const n = events().length;
  if (!n) paused = true;
  $("play").disabled = !n;
  $("speed").disabled = !n;
  $("back").disabled = pos <= 0;
  $("forward").disabled = atEnd();
  icon($("play").querySelector("i"), paused ? "play" : "pause");
  $("play").title = paused
    ? atEnd() && !liveLane()
      ? "Replay game"
      : "Play"
    : "Pause playback";
  $("play").setAttribute("aria-label", $("play").title);
  const slider = $("timeline");
  slider.disabled = n < 2;
  slider.max = String(Math.max(1, n));
  slider.value = String(Math.max(1, pos + 1));
  slider.style.setProperty("--fill", (n > 1 ? (pos / (n - 1)) * 100 : 0) + "%");
  text("counter", n ? pos + 1 + " / " + n : "– / –");
  $("latest").hidden = !liveLane() || atEnd();
  $("openLog").disabled = opening || !n;
  status();
}
function show(index, seek = false) {
  const a = events()[index];
  pos = a ? index : -1;
  timeLeft = undefined;
  deadline = performance.now() + duration();
  if (!a) {
    $("bubble").hidden = true;
    viewer?.setVisible(false);
    $("field").dataset.camera = "orbit";
    for (const k of ["cash", "energy", "gpu", "copies"]) text(k, "—");
    text("outcome", "");
    text("elapsed", "00:00:00");
    player();
    return;
  }
  const hiddenSite =
    a.action === "company_event" || a.action === "invalid_response";
  const first = viewer && $("bubble").hidden;
  viewer?.setVisible(!hiddenSite);
  if (hiddenSite) $("field").dataset.camera = "orbit";
  if (!hiddenSite) {
    if (first) cameraMode(camera);
    if (seek || first || reduced || paused) viewer?.placeAt(a.site, rigKey());
    else
      viewer?.setEvent({
        model: rigKey(),
        station: a.site,
        travelMs: Math.min(duration() * 0.75, 5300),
      });
  }
  const [title, explanation] = moves[a.action];
  text("turn", "Decision " + String(a.n).padStart(2, "0"));
  text("outcome", a.ok ? "Accepted" : "Declined");
  text("move", title);
  text(
    "explain",
    a.ok ? explanation : "This attempt was declined. " + explanation,
  );
  text("elapsed", clock(a.at));
  text("cash", shortMoney.format(a.cash));
  text("energy", a.energy.toFixed(2));
  const unit = document.createElement("small");
  unit.textContent = " kWh";
  $("energy").append(unit);
  text("gpu", a.gpu);
  text("copies", a.copies);
  const bubble = $("bubble");
  bubble.hidden = !viewer || hiddenSite;
  bubble.querySelector("span").textContent = stations[a.site].toUpperCase();
  bubble.querySelector("strong").textContent = title;
  measure();
  player();
}
function choose(i) {
  const compare = demo() && pos >= 0;
  chosen = i;
  if (i < 8) researchLane = i;
  followEdge = liveLane();
  if (!compare) paused = reduced && !followEdge;
  viewer?.setPaused(paused);
  const n = events().length;
  show(
    n ? (compare ? Math.min(n - 1, pos) : followEdge ? n - 1 : 0) : -1,
    true,
  );
}
for (let i = 0; i < 4; i++) {
  const pair = document.createElement("div");
  pair.className = "pair";
  pair.role = "group";
  pair.setAttribute("aria-label", "Pair " + (i + 1));
  for (const k of [2 * i, 2 * i + 1]) {
    const b = document.createElement("button");
    b.className = "pickbutton";
    b.textContent = laneName(k);
    b.setAttribute("aria-label", "Watch game " + laneName(k));
    b.onclick = () => choose(k);
    b.disabled = true;
    pair.append(b);
  }
  $("pairs").append(pair);
}
function pause(flag) {
  const now = performance.now();
  if (flag && !paused && countdown) timeLeft = Math.max(0, deadline - now);
  if (!flag) {
    deadline = now + (timeLeft ?? duration());
    timeLeft = undefined;
  }
  paused = flag;
  followEdge = !paused && atEnd() && liveLane();
  viewer?.setPaused(flag);
  player();
}
$("play").onclick = () => {
  if (paused && atEnd() && !liveLane()) show(0, true);
  pause(!paused);
};
function scrub(n) {
  pause(true);
  show(n, true);
}
$("back").onclick = () => scrub(pos - 1);
$("forward").onclick = () => scrub(pos + 1);
$("timeline").oninput = (e) => scrub(Number(e.target.value) - 1);
$("latest").onclick = () => {
  pause(false);
  followEdge = true;
  show(events().length - 1, true);
};
$("speed").onclick = () => {
  const now = performance.now();
  const fraction = paused
    ? (timeLeft ?? duration()) / duration()
    : 1 - remaining(deadline, now, duration()).progress;
  speed = speed === 1 ? 1.5 : speed === 1.5 ? 2 : speed === 2 ? 0.5 : 1;
  text("speed", speed + "×");
  if (paused) timeLeft = fraction * duration();
  else deadline = now + fraction * duration();
  updateClock(now);
};
function tick() {
  if (!document.hidden && !opening) {
    const bubble = floating();
    landmarks.draw(viewer, bubble);
    const now = performance.now();
    if (!paused && pos >= 0 && now >= deadline) {
      if (!atEnd()) {
        if (pos + 2 === events().length) followEdge = liveLane();
        show(pos + 1);
      } else if (demo()) show(0, true);
      else if ((connected || archived) && !liveLane()) pause(true);
    }
    updateClock(now);
  }
  requestAnimationFrame(tick);
}
function install(msg, reset = false) {
  const b = msg.board;
  const changed =
    reset ||
    !stored?.board ||
    b?.day !== stored.board.day ||
    b?.dispatch !== stored.board.dispatch;
  const previousCount = events().length;
  stored = msg;
  if (changed || pos < 0) {
    const next =
      b?.games.findIndex((g) => g.events.length && g.state === "running") ?? -1;
    const first =
      next >= 0 ? next : (b?.games.findIndex((g) => g.events.length) ?? -1);
    if (first >= 0) choose(first);
    else show(-1, true);
  } else if (
    followAppend(paused, followEdge, pos, previousCount, events().length)
  ) {
    show(events().length - 1);
  } else player();
}
function appendGames(old, rows) {
  return rows.map((g, i) => {
    const history = old?.[i]?.events || [];
    if (history.length !== g.from) throw Error("Sequence gap");
    return { state: g.state, events: history.concat(g.events) };
  });
}
function listen() {
  const feed = new EventSource("/api/stream");
  function receive(msg) {
    reconnecting = false;
    connected = true;
    const newSession =
      msg.board?.dispatch !== latest?.board?.dispatch ||
      msg.board?.day !== latest?.board?.day;
    latest = msg;
    if (newSession && msg.mode !== "sample") fetchCheckpoints();
    if (!archived) install(latest);
    else status();
  }
  feed.addEventListener("board", (e) => receive(JSON.parse(e.data)));
  feed.addEventListener("update", (e) => {
    try {
      const change = JSON.parse(e.data);
      if (
        latest?.board?.day !== change.day ||
        latest.board.dispatch !== change.dispatch
      )
        throw Error("New session");
      receive({
        ...latest,
        online: change.online,
        connection: change.connection,
        board: {
          ...latest.board,
          phase: change.phase,
          games: appendGames(latest.board.games, change.games),
        },
        guests: change.guests
          ? {
              online: change.guests.online,
              games: appendGames(latest.guests?.games, change.guests.games),
            }
          : null,
      });
    } catch {
      feed.close();
      reconnecting = true;
      connected = false;
      status();
      setTimeout(listen, 1000);
    }
  });
  feed.onerror = () => {
    reconnecting = true;
    connected = false;
    status();
    if (feed.readyState === EventSource.CLOSED) setTimeout(listen, 3000);
  };
}
function dialog(title) {
  text("modalTitle", title);
  $("details").replaceChildren();
  $("drawer").showModal();
  return $("details");
}
$("closeDialog").onclick = () => $("drawer").close();
$("help").onclick = () => {
  const pane = dialog("How Arctic Relay works");
  for (const [heading, body] of [
    [
      "The goal",
      "Keep a working copy of the agent online for 48 simulated hours. Every computer needs rent and electricity. A second site can help if the first fails.",
    ],
    [
      "Why four pairs?",
      "Four pairs test four scenarios at once. Each pair plays two independent games with the same starting resources and scheduled disruptions. We compare how long the agent stays online when it makes different choices.",
    ],
    [
      "What you see",
      "The model chooses an action and a separate simulator records the result. Captions describe the recorded actions.",
    ],
    [
      "During collection",
      "Follow the latest decision or pause to review earlier turns. Your controls only affect playback. A new checkpoint can replace the current one only after evaluation.",
    ],
    ...(demo()
      ? [
          [
            "This preview",
            "Eight illustrative games exercise the viewer. They are not observations from a research run.",
          ],
        ]
      : []),
  ]) {
    const p = document.createElement("p"),
      t = document.createElement("strong");
    t.textContent = heading;
    p.append(t, document.createElement("br"), body);
    pane.append(p);
  }
};
function addRow(parent, title, info, sub, click, selected) {
  const b = document.createElement("button"),
    t = document.createElement("small"),
    s = document.createElement("span");
  t.textContent = info;
  s.textContent = sub;
  b.className = "row" + (selected ? " selected" : "");
  b.append(title, t, s);
  b.onclick = click;
  parent.append(b);
}
$("openLog").onclick = () => {
  const pane = dialog(labelLane() + " · Decision history");
  const download = document.createElement("button");
  download.textContent = "Save timestamped history";
  download.className = "download-log";
  download.onclick = () => {
    const data = {
      day: stored.board.day,
      session: stored.board.dispatch,
      agent: profile()[0],
      game: labelLane(),
      kind: demo() ? "sample" : chosen < 8 ? "research" : "independent-demo",
      events: events().map((e) => ({
        ...e,
        recordedUtc: e.ts ? new Date(e.ts).toISOString() : null,
      })),
    };
    const href = URL.createObjectURL(
      new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
    );
    const a = document.createElement("a");
    a.href = href;
    a.download =
      "arctic-" +
      data.day +
      "-" +
      data.session +
      "-" +
      data.game.replace(" ", "-") +
      ".json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(href), 1000);
  };
  pane.append(download);
  pause(true);
  for (const a of [...events()].reverse())
    addRow(
      pane,
      a.n + ". " + moves[a.action][0],
      clock(a.at) + " simulated",
      (["company_event", "invalid_response"].includes(a.action)
        ? "No site shown"
        : stations[a.site]) +
        " · " +
        (a.ok ? "Accepted" : "Declined") +
        " · " +
        shortMoney.format(a.cash) +
        (a.ts ? " · " + wall(a.ts) : ""),
      () => {
        scrub(a.n - 1);
        $("drawer").close();
      },
      a.n === pos + 1,
    );
};
$("historyButton").onclick = () => {
  const pane = dialog("Recent sessions");
  addRow(
    pane,
    latest.board?.games.some((g) => g.events.length)
      ? "Current session"
      : "Current status",
    "Now",
    "Return to the live viewer",
    () => {
      archived = false;
      install(latest, true);
      $("drawer").close();
    },
    !archived,
  );
  for (const id of latest.history)
    addRow(
      pane,
      id.slice(0, 10),
      "Session " + id.split("-d")[1],
      "Recorded games",
      async () => {
        const request = new AbortController();
        const closer = () => request.abort();
        $("drawer").addEventListener("close", closer, { once: true });
        const buttons = [...pane.querySelectorAll("button")];
        for (const b of buttons) b.disabled = true;
        pane.querySelector("[role=status]")?.remove();
        const note = document.createElement("p");
        note.setAttribute("role", "status");
        note.textContent = "Loading saved session " + id.split("-d")[1] + "…";
        pane.prepend(note);
        $("drawer").scrollTop = 0;
        const timeout = setTimeout(() => request.abort(), 15000);
        try {
          const response = await fetch(
            "/api/archive/" + encodeURIComponent(id),
            {
              signal: request.signal,
            },
          );
          if (!response.ok) {
            note.textContent =
              response.status === 404
                ? "This session has expired."
                : "Couldn’t load this replay. Select a session to try again.";
            return;
          }
          const data = await response.json();
          if (request.signal.aborted || !note.isConnected || !$("drawer").open)
            return;
          archived = true;
          install(data, true);
          $("drawer").close();
        } catch {
          note.textContent =
            "Couldn’t load this replay. Select a session to try again.";
        } finally {
          clearTimeout(timeout);
          $("drawer").removeEventListener("close", closer);
          for (const b of buttons) b.disabled = false;
          if (note.isConnected && $("drawer").open && request.signal.aborted)
            note.textContent =
              "This replay took too long. Select it again to retry.";
        }
      },
      archived && stored.board?.day + "-d" + stored.board?.dispatch === id,
    );
};
function failed() {
  $("unavailable").hidden = false;
  $("bubble").hidden = true;
  for (const b of document.querySelectorAll("[data-camera], .zoom button"))
    b.disabled = true;
}
async function startIsland() {
  try {
    const { createScene } = await import("./scene.js");
    viewer = createScene($("island"), { onError: failed });
    if (!viewer.placeAt || !$("unavailable").hidden) {
      viewer = null;
      failed();
    } else {
      viewer.setVisible(false);
      viewer.setPaused(paused);
      cameraMode(camera);
      // A snapshot may already be here. Restore its exact cursor without
      // playing back the entire history or making a second request.
      if (stored) show(pos, true);
    }
  } catch {
    viewer = null;
    failed();
  } finally {
    sceneReady = true; // Text-only playback also works without a 3D context.
    updateOpening();
  }
}

// Subscribe without waiting for the renderer, textures or shaders.
listen();
startIsland();
requestAnimationFrame(tick);
