// Visitor-only status. A countdown is valid only for a buffered next event.
// A live decision can arrive at any time and must never have an invented ETA.
export function playbackCue({
  sample,
  live,
  connected,
  paused,
  following,
  hasEvent,
  atEnd,
  phase,
  history,
}) {
  if (!hasEvent) {
    if (!connected) return ["Reconnecting", "Trying again automatically"];
    if (phase === "collecting" || phase === "starting")
      return ["Starting", "Waiting for the first decision"];
    return [
      "No game playing",
      history ? "Choose a saved replay" : "Waiting for a session",
    ];
  }
  if (!connected && atEnd) return ["Reconnecting", "Showing the last decision"];
  const edge = live && atEnd;
  const kind = sample ? "Preview" : edge && following ? "Live" : "Replay";
  if (paused) {
    if (atEnd && !live && !sample)
      return ["Replay finished", "Press play to restart"];
    return [
      sample ? "Preview paused" : live ? "Paused" : "Replay paused",
      "Press play to continue",
    ];
  }
  if (edge && following) return [kind, "Waiting for the next decision"];
  if (!atEnd || sample) return [kind, "Next decision in", true];
  return [kind, "Last decision"];
}

// Reconnects and other lanes can refresh a whole board. Only follow an
// append to the selected lane if this visitor was already at its live edge.
export function followAppend(
  paused,
  following,
  cursor,
  previousCount,
  newCount,
) {
  return (
    !paused &&
    following &&
    cursor >= 0 &&
    cursor === previousCount - 1 &&
    newCount > previousCount
  );
}

export function remaining(deadline, now, interval) {
  const ms = Math.max(0, Math.min(interval, deadline - now));
  return {
    seconds: Math.ceil(ms / 1000),
    progress: 1 - ms / interval,
  };
}

export function openingCopy({ sceneReady, hasSnapshot, reconnecting, replay }) {
  if (sceneReady && hasSnapshot) return null;
  if (!hasSnapshot && reconnecting)
    return ["Reconnecting to Arctic Relay", "We’ll keep trying automatically."];
  if (!hasSnapshot && sceneReady)
    return [
      "Connecting to the game feed",
      "Checking for live games and saved sessions.",
    ];
  if (hasSnapshot)
    return [
      replay ? "Opening a replay" : "Preparing the island",
      "Loading the 3D scene…",
    ];
  return [
    "Loading Arctic Relay",
    "Connecting to the game feed and preparing the island.",
  ];
}
