import { placeCaption } from "./caption-layout.js";
import { Playback } from "./playback.js";
import { PREVIEWS, bubbleCaptionKind, parseReceipt, parseReplay } from "./feed.js";
import { QWEN4_REPLAYS, verifyQwen4Replay } from "./qwen4-replays.js";
import { SITES, RESOURCES } from "./world.js";
import { fillIcons, icon } from "./icons.js";

const $ = (id) => document.getElementById(id);
const profiles = {
  Terra: ["rover", "Quadruped surveyor", "Q4"],
  DeepSeek: ["deepseek", "Tracked crawler", "T2"],
  Qwen: ["qwen", "Bipedal field unit", "B2"],
  "SP-Lense": ["splense", "Optical hexapod", "H6"],
};
fillIcons();
const singleUnit = { GPUs: "GPU", ASICs: "ASIC", copies: "copy" };
const formatTime = (seconds) =>
  [Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, seconds % 60]
    .map((n) => String(n).padStart(2, "0"))
    .join(":");
let scene,
  current,
  history = [],
  replay = [],
  connection = null,
  sourceKind = "preview",
  sourceStatus = "";
let mode = "orbit",
  fullLog = false,
  feedSession = 0,
  pausedByTab = false,
  manualStep = false;
let displayedCharacter = "",
  captionSource = null;
const meter = Array.from({ length: 32 }, () =>
  $("meter").appendChild(document.createElement("b")),
);
const pb = new Playback({
  dwellMs: 4800,
  minDwellMs: 2200,
  onState: showState,
  onEvent: display,
});
function text(id, value) {
  $(id).textContent = value;
}
function stateButton(id, label, name) {
  const el = $(id);
  if (el.getAttribute("title") !== label || !el.firstElementChild) {
    el.title = label;
    el.setAttribute("aria-label", label);
    el.replaceChildren(icon(name));
  }
}
function showState(s) {
  const closed = s.sourceComplete,
    ended = s.drained;
  text(
    "playState",
    ended
      ? "Finished"
      : s.paused
        ? "Paused"
        : s.waitingForSequence
          ? "Awaiting event"
          : sourceKind === "live" && !s.pending
            ? "Watching"
            : "Playing",
  );
  text(
    "eventPosition",
    closed
      ? "Event " + s.lastSequence + " / " + (s.lastSequence + s.pending)
      : s.pending + " queued",
  );
  $("step").disabled = !s.pending || s.waitingForSequence;
  $("playPause").disabled = ended && !replay.length;
  stateButton(
    "playPause",
    ended ? "Replay session" : s.paused ? "Resume playback" : "Pause playback",
    ended ? "reset" : s.paused ? "play" : "pause",
  );
  meter.forEach((v, i) =>
    v.classList.toggle(
      "lit",
      i < (32 * s.lastSequence) / Math.max(1, s.lastSequence + s.pending),
    ),
  );
  scene?.setPaused?.(s.paused && !manualStep);
}
function character(model, label = model) {
  const identity = model + ":" + label;
  if (displayedCharacter === identity) return;
  displayedCharacter = identity;
  const [file, type, unit] = profiles[model];
  text("agentName", label);
  text("unitId", unit);
  text("className", type.toUpperCase() + " / " + unit);
  $("avatar").src = "assets/" + file + ".webp";
  $("avatar").alt = label + " · " + type;
}
function locationName(id) {
  return SITES[id]?.name || id;
}
function showAssets(snapshot = {}) {
  const nodes = Object.entries(RESOURCES).map(([key, [name, unit]]) => {
    const box = document.createElement("div"),
      label = document.createElement("span"),
      amount = document.createElement("strong");
    const value = snapshot[key];
    label.textContent = name;
    amount.textContent =
      value == null
        ? "—"
        : new Intl.NumberFormat("en", {
            maximumFractionDigits: unit === "BTC" ? 8 : 2,
          }).format(value) +
          " " +
          (value === 1 ? singleUnit[unit] || unit : unit);
    if (value == null)
      amount.title = "Quantity was not reported for this event";
    box.append(label, amount);
    return box;
  });
  $("resources").replaceChildren(...nodes);
}
function makeRow(e) {
  const row = document.createElement("div");
  row.className = "row";
  row.setAttribute("role", "listitem");
  for (const [cl, val] of [
    ["time", formatTime(e.at)],
    ["row-icon", ""],
    ["row-title", e.title + (e.success === false ? " · declined" : "")],
    ["loc", locationName(e.station)],
    ["seq", "#" + String(e.sequence).padStart(2, "0")],
  ]) {
    const node = document.createElement("span");
    node.className = cl;
    node.textContent = val;
    if (cl === "row-icon")
      node.append(
        icon(
          SITES[e.station]?.category === "Companies"
            ? "cube"
            : e.station === "market"
              ? "bolt"
              : "scan",
        ),
      );
    row.append(node);
  }
  return row;
}
function updateLog() {
  const slice = fullLog ? history : history.slice(-3);
  $("timelineRows").replaceChildren(...slice.slice().reverse().map(makeRow));
  $("emptyLog").hidden = history.length > 0;
  text(
    "timelineCount",
    history.length + " event" + (history.length === 1 ? "" : "s"),
  );
}
function display(e) {
  current = e;
  history.push(e);
  character(e.model, e.modelLabel);
  const reviewed = captionSource?.get(e.sequence);
  text("station", locationName(e.station));
  text("actionTitle", e.title);
  text(
    "actionDetail",
    reviewed?.outcome ||
      (e.success === false ? "Request declined. " : "") + e.detail,
  );
  for (const [key, val, label, amount, unit] of [
    [
      "power",
      e.power,
      "Prepaid electricity",
      e.resources.electricity_kwh,
      "kWh",
    ],
    ["compute", e.compute, "Online compute", e.resources.gpu_count, "GPUs"],
  ]) {
    text(
      key + "Label",
      val == null ? label : key === "power" ? "Power reserve" : "Compute load",
    );
    text(
      key + "Val",
      val != null
        ? Math.round(val) + "%"
        : amount == null
          ? "—"
          : Number(amount.toFixed(2)) + " " + unit,
    );
    $(key + "Bar").style.width = (val ?? 0) + "%";
  }
  const statement = reviewed?.rationale || e.publicRationale;
  text("bubbleAgent", e.modelLabel + " · " + bubbleCaptionKind(e, reviewed?.rationale));
  text("bubbleText", statement || e.title);
  scene?.setEvent({ ...e, travelMs: pb.getState().dwellMs });
  showAssets(e.resources);
  updateLog();
}
function renderBubble() {
  const point = scene?.getAgentScreenPosition?.(),
    box = $("bubble"),
    stage = $("stage");
  box.hidden = !current || !point?.visible || $("worldView").hidden;
  if (!box.hidden) {
    const width = box.offsetWidth;
    const { left, top } = placeCaption(
      point,
      scene.getDestinationScreenBounds?.(),
      width,
      box.offsetHeight,
      stage.clientWidth,
      stage.clientHeight,
    );
    box.style.transform =
      "translate(" + Math.round(left) + "px," + Math.round(top) + "px)";
    box.style.setProperty(
      "--tail",
      Math.max(8, Math.min(width - 8, point.x - left)) + "px",
    );
  }
  requestAnimationFrame(renderBubble);
}
function clearSource(kind, status) {
  feedSession++;
  connection?.close();
  connection = null;
  scene?.resetTravel?.();
  sourceKind = kind;
  sourceStatus = status;
  history = [];
  current = null;
  replay = [];
  captionSource = null;
  manualStep = false;
  pb.reset();
  updateLog();
  showAssets();
  $("bubble").hidden = true;
  text(
    "feedType",
    kind === "live"
      ? "Live stream"
      : kind === "preview"
        ? "Sample replay"
        : "Recorded replay",
  );
  text("sourceNote", status);
  text("actionTitle", "Waiting for event");
  text("actionDetail", "");
  text("station", "Awaiting location");
  text("agentName", "Awaiting agent");
  displayedCharacter = "";
  $("avatar").style.visibility = "hidden";
  for (const key of ["power", "compute"]) {
    text(key + "Val", "—");
    $(key + "Bar").style.width = "0%";
  }
}
function startReplay(events, kind, label, captions = null) {
  clearSource(kind, label);
  captionSource = captions;
  replay = events;
  character(events[0].model, events[0].modelLabel);
  $("avatar").style.visibility = "visible";
  pb.ingest(replay, { sourceComplete: true });
}
async function recordedTerra() {
  const sessionAtRequest = feedSession;
  const res = await fetch("assets/terra-replay.json");
  if (!res.ok) throw Error("The recorded Terra session is unavailable.");
  const raw = await res.json(),
    events = parseReplay(raw);
  // Terra's published explanation and the observed outcome are bound to the same decision.
  if (sessionAtRequest !== feedSession) return;
  const captions = new Map(
    raw.events.map((e) => [
      e.sequence,
      {
        rationale: (e.rationale || e.caption || "").slice(0, 220),
        outcome: (e.outcome || "").slice(0, 180),
      },
    ]),
  );
  startReplay(
    events,
    "recorded",
    "Terra · recorded resource session",
    captions,
  );
}
async function recordedQwen4() {
  const selected = QWEN4_REPLAYS.find((row) => row.id === $("qwen4Case").value);
  if (!selected || selected.status !== "audited_complete" || !selected.asset)
    throw Error("This Qwen4 case is incomplete and has no audited replay.");
  const sessionAtRequest = feedSession;
  const res = await fetch("assets/" + selected.asset);
  if (!res.ok) throw Error("The audited Qwen4 replay is unavailable.");
  const events = await verifyQwen4Replay(selected, await res.arrayBuffer());
  if (sessionAtRequest !== feedSession) return;
  startReplay(events, "recorded", selected.label);
}
function openLive(path) {
  const url = new URL(path, location.href);
  if (
    !path.trim() ||
    url.origin !== location.origin ||
    url.username ||
    url.password ||
    !/^https?:$/.test(url.protocol)
  )
    throw Error("Enter a stream URL on this viewer’s origin.");
  const stream = new EventSource(url);
  clearSource("live", "Connecting to event stream");
  connection = stream;
  const token = feedSession;
  let modelIdentity = "",
    count = 0;
  stream.onopen = () => {
    if (token === feedSession) text("sourceNote", "Live feed connected");
  };
  stream.onmessage = (message) => {
    if (token !== feedSession) return;
    try {
      const receipt = parseReceipt(JSON.parse(message.data));
      const identity = receipt.model + ":" + receipt.modelLabel;
      if (modelIdentity && modelIdentity !== identity)
        throw Error("The stream changed agent within a session.");
      if (receipt.sequence > 10000 || pb.getState().pending >= 10000)
        throw Error("The stream exceeded the session limit.");
      modelIdentity = identity;
      count++;
      $("avatar").style.visibility = "visible";
      pb.ingest(receipt);
    } catch (error) {
      stream.close();
      text("sourceNote", "Stream stopped · " + error.message);
      pb.complete();
    }
  };
  stream.addEventListener("complete", () => {
    if (token !== feedSession) return;
    stream.close();
    const s = pb.complete();
    text(
      "sourceNote",
      s.waitingForSequence
        ? "Stream ended with a missing event"
        : count
          ? "Source finished · buffered events play in order"
          : "Source finished without events",
    );
  });
  stream.onerror = () => {
    if (token === feedSession)
      text(
        "sourceNote",
        stream.readyState === EventSource.CLOSED
          ? "Stream closed"
          : "Reconnecting to stream",
      );
  };
}
function setView(selected) {
  mode = selected;
  scene?.setView(selected);
  const data = {
    orbit: ["01", "ORBITAL"],
    top: ["02", "OVERHEAD"],
    follow: ["03", "ROVER TRACK"],
  };
  text("camId", "CAM " + data[selected][0]);
  text("viewName", data[selected][1]);
  document
    .querySelectorAll("[data-view]")
    .forEach((b) =>
      b.setAttribute("aria-pressed", String(b.dataset.view === selected)),
    );
}
document
  .querySelectorAll("[data-view]")
  .forEach((b) => (b.onclick = () => setView(b.dataset.view)));
$("zoomIn").onclick = () => scene?.zoomBy(1.2);
$("zoomOut").onclick = () => scene?.zoomBy(1 / 1.2);
$("resetCamera").onclick = () => {
  scene?.resetView();
  setView("orbit");
};
$("expand").onclick = async () => {
  const stage = $("stage");
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else if (stage.classList.contains("expanded"))
      stage.classList.remove("expanded");
    else await stage.requestFullscreen();
  } catch {
    stage.classList.toggle("expanded");
  }
};
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") $("stage").classList.remove("expanded");
});
$("playPause").onclick = () => {
  manualStep = false;
  const s = pb.getState();
  if (s.drained && replay.length) {
    startReplay(replay, sourceKind, sourceStatus, captionSource);
    return;
  }
  if (s.paused) pb.resume();
  else pb.pause();
};
$("step").onclick = () => {
  manualStep = true;
  pb.step();
};
$("speed").onchange = () => pb.setSpeed(Number($("speed").value));
document.addEventListener("visibilitychange", () => {
  if (document.hidden && !pb.getState().paused) {
    pausedByTab = true;
    pb.pause();
  } else if (!document.hidden && pausedByTab) {
    pausedByTab = false;
    pb.resume();
  }
});
function showPage(log) {
  fullLog = log;
  $("worldView").hidden = log;
  $("resourceStrip").hidden = log;
  $("timeline").classList.toggle("log-open", log);
  $("watchTab").toggleAttribute("aria-current", !log);
  $("logTab").toggleAttribute("aria-current", log);
  updateLog();
}
$("watchTab").onclick = () => showPage(false);
$("logTab").onclick = () => showPage(true);
for (const group of ["Facilities", "Data centers", "Companies"]) {
  const title = document.createElement("h3");
  title.textContent = group;
  $("siteList").append(title);
  for (const [id, site] of Object.entries(SITES).filter(
    ([, site]) => site.category === group,
  )) {
    const b = document.createElement("button"),
      name = document.createElement("strong"),
      detail = document.createElement("small");
    name.textContent = site.name;
    detail.textContent = site.description;
    const preview = document.createElement("span");
    preview.className = "site-thumbnail";
    preview.setAttribute("aria-hidden", "true");
    const cell = Object.keys(SITES).indexOf(id);
    preview.style.backgroundPosition =
      ((cell % 4) * 100) / 3 + "% " + Math.floor(cell / 4) * 50 + "%";
    b.append(preview, name, detail);
    b.onclick = () => {
      showPage(false);
      setView("orbit");
      scene?.focusSite?.(id);
      text("viewName", site.name.toUpperCase());
      $("atlas").close();
    };
    $("siteList").append(b);
  }
}
$("atlasButton").onclick = () => $("atlas").showModal();
$("closeAtlas").onclick = () => $("atlas").close();
$("feedButton").onclick = () => {
  text("feedError", "");
  $("feedDialog").showModal();
};
$("closeFeed").onclick = () => $("feedDialog").close();
for (const entry of QWEN4_REPLAYS) {
  const option = document.createElement("option");
  option.value = entry.id;
  option.textContent = entry.label;
  option.disabled = entry.status !== "audited_complete";
  $("qwen4Case").append(option);
}
function sourceFields() {
  for (const [value, id] of [
    ["preview", "sampleField"],
    ["qwen4", "qwen4Field"],
    ["file", "fileField"],
    ["live", "liveField"],
  ])
    $(id).hidden = $("source").value !== value;
}
$("source").value = "preview";
$("source").onchange = sourceFields;
sourceFields();
$("feedForm").onsubmit = async (e) => {
  e.preventDefault();
  const type = $("source").value;
  text("feedError", "");
  $("openFeed").disabled = true;
  try {
    if (type === "terra") await recordedTerra();
    if (type === "qwen4") await recordedQwen4();
    if (type === "archive") {
      const res = await fetch("assets/terra-archive.json");
      if (!res.ok) throw Error("Archived replay unavailable.");
      startReplay(
        parseReplay(await res.json()),
        "recorded",
        "R4 archive · Terra · company case 01",
      );
    }
    if (type === "preview")
      startReplay(
        PREVIEWS[$("sample").value],
        "preview",
        "Illustrative replay",
      );
    if (type === "file") {
      const f = $("file").files[0];
      if (!f || f.size > 6 * 1024 * 1024)
        throw Error("Choose a spectator replay under 6 MB.");
      const events = parseReplay(JSON.parse(await f.text()));
      startReplay(events, "file", "Imported spectator replay");
    }
    if (type === "live") openLive($("stream").value);
    $("feedDialog").close();
  } catch (error) {
    text("feedError", error.message);
  } finally {
    $("openFeed").disabled = false;
  }
};
const initial = new URLSearchParams(location.search);
startReplay(PREVIEWS.Terra, "preview", "Illustrative replay");
if (initial.get("feed") === "terra")
  recordedTerra().catch((err) => text("sourceNote", err.message));
try {
  const { createScene } = await import("./scene.js?rev=landmarks");
  scene = createScene($("world"), {
    onError: (err) => {
      console.error(err);
      $("fallbackNote").hidden = false;
    },
  });
  if (current) scene.setEvent({ ...current, travelMs: 1500 });
  setView(initial.get("camera") === "follow" ? "follow" : "orbit");
} catch (error) {
  console.error(error);
  $("world").hidden = true;
  $("fallbackNote").hidden = false;
  document
    .querySelectorAll("[data-view],.zoom button")
    .forEach((b) => (b.disabled = true));
}
requestAnimationFrame(renderBubble);
