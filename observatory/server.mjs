import { createServer } from "node:http";
import { existsSync, readFileSync, statSync, createReadStream } from "node:fs";
import { dirname, extname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { createHash, createHmac } from "node:crypto";
import { gzipSync } from "node:zlib";
import { Store, authorized, validate, nameOf } from "./board.mjs";
import { isSupervised } from "./web/catalog.js";
import { ResearchStore, validateResearch, maxBytes } from "./research.mjs";

const root = join(dirname(fileURLToPath(import.meta.url)), "web");
const shared = join(root, "../../web");
const reusable =
  /^(?:(?:island|roads|road-layout|world|building-kit|buildings|company-buildings|coast|data-centers|facility-buildings|software-view)\.js|mark\.svg|assets\/terrain\/[a-z-]+\.webp|vendor\/(?:fonts\/[a-z-]+\.woff2|three\/[A-Za-z.]+\.js))$/;
const encodable = /\.(js|css|html|svg)$/;
const zipped = new Map();
const mimes = {
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".html": "text/html; charset=utf-8",
  ".webp": "image/webp",
  ".jpg": "image/jpeg",
  ".svg": "image/svg+xml",
  ".woff2": "font/woff2",
};
const send = (res, code, data) => {
  res.writeHead(code, { "Content-Type": "application/json; charset=utf-8" });
  res.end(JSON.stringify(data));
};
const LIMIT = maxBytes;
// Summarize only the retained, public Qwen boards. Exclude previews, guests,
// unfinished games and technical stops. Elapsed time ends at the last public action.
export function recentSessions(history) {
  const sessions = [];
  for (const { day, dispatch, games } of history.values()) {
    const finished = games.filter(
      (g) => g.state === "complete" && g.events.length,
    );
    if (!finished.length) continue;
    let seconds = 0,
      backedUp = 0,
      dropped = 0,
      restored = 0;
    for (const { events } of finished) {
      seconds += events.at(-1).at;
      const backup = events.findIndex((e) => e.copies >= 2);
      if (backup < 0) continue;
      backedUp++;
      const drop = events.findIndex((e, i) => i > backup && e.copies === 1);
      if (drop < 0) continue;
      dropped++;
      if (events.some((e, i) => i > drop && e.copies >= 2)) restored++;
    }
    sessions.push({
      day,
      dispatch,
      games: finished.length,
      seconds,
      backedUp,
      dropped,
      restored,
    });
  }
  return sessions.slice(-8);
}

export async function makeServer({
  demo = false,
  key = "",
  dir,
  now = Date.now,
} = {}) {
  if (demo && key) throw Error("Sample mode cannot receive external data");
  if (key && key.length < 32)
    throw Error(
      "Use a dedicated, random relay secret of at least 32 characters",
    );
  const sample = demo ? (await import("./demo.mjs")).sampleBoard() : null;
  const store = new Store(demo ? null : dir),
    clients = new Set();
  const guests = new Store(demo || !dir ? null : join(dir, "guests"), 2);
  const research = new ResearchStore(
    demo || !dir ? null : join(dir, "research-v1"),
    now(),
  );
  const guestKey = key
    ? createHmac("sha256", key).update("arctic-guests-v1").digest("hex")
    : "";
  const view = () => {
    if (demo)
      return { mode: "sample", online: false, board: sample, history: [] };
    const out = store.view(now()),
      guest = guests.view(now());
    if (
      out.board &&
      !isSupervised(out.board.phase) &&
      guest.board &&
      nameOf(out.board) === nameOf(guest.board)
    ) {
      out.guests = { online: guest.online, games: guest.board.games };
    }
    return out;
  };
  const map = readFileSync(join(root, "index.html"), "utf8").match(
    /<script type="importmap">([^<]+)<\/script>/,
  )[1];
  const hash = createHash("sha256").update(map).digest("base64");
  const csp =
    "default-src 'none'; script-src 'self' 'sha256-" +
    hash +
    "'; connect-src 'self'; style-src 'self'; img-src 'self' data: blob:; font-src 'self'; frame-ancestors 'self' https://www.sp-lense.com https://sp-lense.com https://sites.google.com https://www.gstatic.com https://*.googleusercontent.com; base-uri 'none'; form-action 'none'";
  let revision = 0;
  const packet = (event, data) =>
    "id: " +
    revision +
    "\nevent: " +
    event +
    "\ndata: " +
    JSON.stringify(data) +
    "\n\n";
  let previous = view();
  const sameSession = (a, b) => a && b && nameOf(a) === nameOf(b);
  function delta(before, after) {
    return after.map((g, i) => ({
      state: g.state,
      from: before?.[i]?.events?.length || 0,
      events: g.events.slice(before?.[i]?.events?.length || 0),
    }));
  }
  function broadcast() {
    const state = view();
    revision++;
    let msg;
    if (sameSession(previous.board, state.board)) {
      msg = packet("update", {
        revision,
        connection: state.connection,
        online: state.online,
        phase: state.board.phase,
        day: state.board.day,
        dispatch: state.board.dispatch,
        games: delta(previous.board.games, state.board.games),
        guests: state.guests
          ? {
              online: state.guests.online,
              games: delta(previous.guests?.games, state.guests.games),
            }
          : null,
      });
    } else msg = packet("board", state);
    previous = state;
    for (const out of clients) {
      if (out.writableLength > LIMIT) out.destroy();
      else out.write(msg);
    }
  }
  const heartbeat = setInterval(() => {
    const state = view();
    if (
      state.connection !== previous.connection ||
      state.guests?.online !== previous.guests?.online
    )
      broadcast();
    for (const out of clients) out.write(": keep-alive\n\n");
  }, 10000);
  heartbeat.unref();
  const server = createServer(async (req, res) => {
    res.setHeader("Cache-Control", "no-store");
    res.setHeader("Content-Security-Policy", csp);
    res.setHeader("X-Content-Type-Options", "nosniff");
    res.setHeader("Referrer-Policy", "no-referrer");
    res.setHeader(
      "Permissions-Policy",
      "camera=(), microphone=(), geolocation=()",
    );
    const path = req.url.split("?")[0];
    const researchRequest =
      path === "/internal/research" || path === "/internal/research/verify";
    if (
      (researchRequest ||
        ["/internal/board", "/internal/guests", "/internal/verify"].includes(
          path,
        )) &&
      req.method === "POST"
    ) {
      if (!key || demo || req.headers.origin)
        return send(res, 403, { error: "disabled" });
      const len = Number(req.headers["content-length"]);
      if (!Number.isInteger(len) || len < 1 || len > LIMIT)
        return send(res, 413, { error: "size" });
      try {
        const blocks = [];
        let size = 0;
        for await (const block of req) {
          size += block.length;
          if (size > LIMIT) throw Error();
          blocks.push(block);
        }
        const body = Buffer.concat(blocks);
        const guest = path === "/internal/guests";
        if (!authorized(req.headers, body, guest ? guestKey : key, now()))
          return send(res, 401, { error: "unauthorized" });
        if (researchRequest) {
          const record = validateResearch(JSON.parse(body), now());
          const result =
            path === "/internal/research/verify"
              ? 200
              : research.put(record, now());
          if (result !== 200)
            return send(res, result, {
              error:
                result === 409
                  ? "conflicting summary"
                  : "summary storage unavailable",
            });
          return send(res, 200, {
            ok: true,
            day: record.day,
            updated: record.updated,
            rev: createHash("sha256").update(body).digest("hex"),
          });
        }
        const board = validate(JSON.parse(body), guest ? 2 : 8);
        if (path === "/internal/verify")
          return send(res, 200, {
            ok: true,
            games: board.games.length,
            rev: createHash("sha256").update(body).digest("hex"),
          });
        if (
          guest &&
          (!sameSession(board, store.last) || board.phase !== "collecting")
        )
          return send(res, 409, { error: "wrong session" });
        if (
          guest &&
          board.games.some((g) =>
            g.events.some((e) =>
              ["company_event", "invalid_response"].includes(e.action),
            ),
          )
        )
          throw Error();
        if (
          (guest ? guests : store).receive(
            board,
            Number(req.headers["x-observed-at"]),
            now(),
          )
        )
          broadcast();
        return send(res, 200, { ok: true });
      } catch {
        return send(res, 422, { error: "invalid snapshot" });
      }
    }
    if (req.method !== "GET" && req.method !== "HEAD")
      return send(res, 405, { error: "read only" });
    if (path === "/healthz") return send(res, 200, { ok: true, version: 2 });
    if (path === "/api/pulse") {
      const { online, board } = view();
      return send(res, 200, {
        online,
        phase: board?.phase || "offline",
        day: board?.day || null,
        dispatch: board?.dispatch || 0,
        turn:
          online && board?.phase === "collecting"
            ? Math.max(0, ...board.games.map((g) => g.events.length))
            : 0,
      });
    }
    if (path === "/api/research") {
      if (research.unavailable)
        return send(res, 503, { error: "summary storage unavailable" });
      const payload = JSON.stringify(research.view());
      res.setHeader("Content-Type", "application/json; charset=utf-8");
      res.setHeader("Vary", "Accept-Encoding");
      if (req.method === "HEAD") return res.end();
      if (
        payload.length > 1024 &&
        /\bgzip\b/.test(req.headers["accept-encoding"] || "")
      ) {
        res.setHeader("Content-Encoding", "gzip");
        return res.end(gzipSync(payload, { level: 1 }));
      }
      return res.end(payload);
    }
    if (path === "/api/results") {
      const { online, board } = view();
      const result = { sessions: demo ? [] : recentSessions(store.history) };
      if (online && isSupervised(board?.phase)) result.phase = board.phase;
      return send(res, 200, result);
    }
    if (path === "/api/state") return send(res, 200, view());
    if (path.startsWith("/api/archive/")) {
      const item = store.history.get(path.slice("/api/archive/".length));
      if (!item) return send(res, 404, { error: "unavailable" });
      return send(res, 200, {
        mode: "archive",
        online: false,
        board: item,
        guests: guests.history.has(nameOf(item))
          ? { online: false, games: guests.history.get(nameOf(item)).games }
          : null,
        history: view().history,
      });
    }
    if (path === "/api/stream" && req.method === "GET") {
      if (clients.size >= 128) return send(res, 503, { error: "busy" });
      res.writeHead(200, {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache, no-transform",
        Connection: "keep-alive",
        "X-Accel-Buffering": "no",
      });
      clients.add(res);
      // Send a complete ordered snapshot on subscribe/reconnect. Never replay a partial event.
      res.socket?.setNoDelay(true);
      res.flushHeaders();
      res.write("retry: 1800\n" + packet("board", view()));
      res.on("close", () => clients.delete(res));
      return;
    }
    const name =
      path === "/"
        ? "index.html"
        : path === "/results" || path === "/results/"
          ? "results.html"
          : path.slice(1);
    if (
      !path.startsWith("/") ||
      !name.split("/").every((s) => /^[a-zA-Z0-9][a-zA-Z0-9_.-]*$/.test(s)) ||
      !mimes[extname(name)]
    )
      return send(res, 404, { error: "not found" });
    let local = join(root, name);
    if (!existsSync(local) && reusable.test(name)) local = join(shared, name);
    if (!existsSync(local) || !statSync(local).isFile())
      return send(res, 404, { error: "not found" });
    res.setHeader("Content-Type", mimes[extname(name)]);
    if (name.startsWith("vendor/") || name.startsWith("assets/"))
      res.setHeader("Cache-Control", "public, max-age=86400");
    if (
      encodable.test(name) &&
      /\bgzip\b/.test(req.headers["accept-encoding"] || "")
    ) {
      const k = name + ":" + statSync(local).mtimeMs;
      if (!zipped.has(k)) zipped.set(k, gzipSync(readFileSync(local)));
      res.setHeader("Content-Encoding", "gzip");
      res.setHeader("Vary", "Accept-Encoding");
      return res.end(req.method === "HEAD" ? undefined : zipped.get(k));
    }
    if (req.method === "HEAD") return res.end();
    createReadStream(local)
      .on("error", () => res.destroy())
      .pipe(res);
  });
  server.on("close", () => clearInterval(heartbeat));
  server.requestTimeout = 15000;
  server.headersTimeout = 10000;
  return server;
}
if (
  process.argv[1] &&
  pathToFileURL(process.argv[1]).href === import.meta.url
) {
  const demo = process.argv.includes("--preview"),
    container = process.argv.includes("--container");
  if (demo && container) throw Error("Sample mode is local only");
  const host = container ? "0.0.0.0" : "127.0.0.1";
  const port = Number(process.env.PORT || (demo ? 8527 : 8528));
  const key = demo ? "" : process.env.OBS_PUSH_TOKEN || "";
  if (container && !key) throw Error("Missing private relay secret");
  const srv = await makeServer({
    demo,
    key,
    dir: process.env.OBS_STATE_DIR || ".local/replays",
  });
  srv.listen(port, host, () =>
    console.log(
      (demo ? "Sample viewer" : "Read-only viewer") +
        " at http://" +
        host +
        ":" +
        srv.address().port,
    ),
  );
}
