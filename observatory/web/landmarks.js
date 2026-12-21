// Layout uses local CSS pixels throughout, including on high-DPI displays.
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const box = (x, y, w, h) => ({ left: x, top: y, right: x + w, bottom: y + h });
const overlap = (a, b, pad = 0) =>
  a.left < b.right + pad &&
  a.right > b.left - pad &&
  a.top < b.bottom + pad &&
  a.bottom > b.top - pad;
const contains = (r, x, y, p = 0) =>
  x >= r.left - p && x <= r.right + p && y >= r.top - p && y <= r.bottom + p;

function side(a, b, p) {
  return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
}
function crosses(a, b, c, d) {
  return side(a, b, c) * side(a, b, d) < 0 && side(c, d, a) * side(c, d, b) < 0;
}
function cuts(a, b, r) {
  if (
    Math.max(a.x, b.x) < r.left ||
    Math.min(a.x, b.x) > r.right ||
    Math.max(a.y, b.y) < r.top ||
    Math.min(a.y, b.y) > r.bottom
  )
    return false;
  if (contains(r, a.x, a.y) || contains(r, b.x, b.y)) return true;
  const tl = { x: r.left, y: r.top },
    br = { x: r.right, y: r.bottom };
  return (
    crosses(a, b, tl, br) ||
    crosses(a, b, { x: r.right, y: r.top }, { x: r.left, y: r.bottom })
  );
}

// When part of a roof is behind a control or the rover, connect to the
// nearest exposed part of the building instead of drawing through the rover.
function visibleAnchor(s, keep, width, height) {
  const x = clamp(s.x, 6, width - 6),
    y = clamp(s.y, 6, height - 6);
  const available = (a, b) => !keep.some((r) => contains(r, a, b, 4));
  if (available(x, y)) return { ...s, x, y };
  const options = [];
  for (const ix of [0.5, 0.25, 0.75, 0.08, 0.92]) {
    for (const iy of [0.08, 0.25, 0.4, 0.6, 0.85]) {
      const u = s.left + (s.right - s.left) * ix,
        v = s.top + (s.bottom - s.top) * iy;
      if (available(u, v))
        options.push({ x: u, y: v, d: (x - u) ** 2 + (y - v) ** 2 });
    }
  }
  options.sort((a, b) => a.d - b.d);
  if (options.length) return { ...s, x: options[0].x, y: options[0].y };
  return s.active ? { ...s, x, y, covered: true } : null;
}

// Preserve the roof as the preferred anchor. If a caption or control would
// cut its pointer, try the near side of the same roof or a visible facade.
function connect(s, rect, keep, placed) {
  const candidates = [
    [s.x, s.y],
    [s.left + (s.right - s.left) * 0.28, s.top + (s.bottom - s.top) * 0.22],
    [s.left + (s.right - s.left) * 0.72, s.top + (s.bottom - s.top) * 0.22],
    [(s.left + s.right) / 2, s.top + (s.bottom - s.top) * 0.55],
  ];
  let nearest = null;
  for (const [x, y] of candidates) {
    const target = { x, y };
    const foot = {
      x: clamp(x, rect.left + 5, rect.right - 5),
      y: clamp(y, rect.top, rect.bottom),
    };
    if (y > rect.top && y < rect.bottom)
      foot.x = x < rect.left ? rect.left : rect.right;
    const distance = Math.hypot(foot.x - x, foot.y - y);
    if (contains(rect, x, y, 4)) continue;
    if (keep.some((r) => contains(r, x, y, 2) || cuts(target, foot, r)))
      continue;
    let extra = x === s.x && y === s.y ? 0 : 15;
    for (const other of placed) {
      if (cuts(target, foot, other)) extra += 155;
      if (crosses(target, foot, other.anchor, other.foot)) extra += 80;
    }
    const cost = extra + distance * 0.45;
    if (!nearest || cost < nearest.cost) nearest = { cost, foot, target };
    if (!extra && distance < 80) break;
  }
  return nearest;
}

// On phones, the whole island may fit into just a few text widths. Keep
// ordered rows outside the roofs so that the street grid remains visible.
function compactOverview(anchors, width, height, keep) {
  if (width > 500 || height < 390 || anchors.length < 10 || anchors.length > 13)
    return null;
  const byY = anchors.slice().sort((a, b) => a.y - b.y);
  const topGap = Math.max(
    6,
    ...keep.filter((r) => r.top < 24).map((r) => r.bottom + 5),
  );
  const lowerGap = Math.min(
    height - 6,
    ...keep.filter((r) => r.bottom > height - 105).map((r) => r.top - 5),
  );
  const step = Math.max(...anchors.map((s) => s.h)) + 4;
  // Try the natural split first. A rotated camera can put a different number
  // of buildings on each side, so also try both neighboring splits.
  const sizes = [7, 6, 5].filter((i) => anchors.length - i <= 7);
  sizes.sort((a, b) => byY[b].y - byY[b - 1].y - (byY[a].y - byY[a - 1].y));
  for (const count of sizes) {
    const result = [];
    let failed = false;
    for (const side of [-1, 1]) {
      const slice = (side === -1 ? byY.slice(0, count) : byY.slice(count)).sort(
        (a, b) => a.x - b.x,
      );
      const middle = (slice.length - 1) / 2;
      const center = slice.length % 2 ? slice[middle] : null;
      const left = slice.slice(0, Math.floor(slice.length / 2));
      const right = slice.slice(Math.ceil(slice.length / 2)).reverse();
      const leftEdge = 6 + Math.max(...left.map((s) => s.w));
      const rightEdge = width - 6 - Math.max(...right.map((s) => s.w));
      const edge = side === -1 ? Math.ceil(topGap) : Math.floor(lowerGap);
      const rows = Math.max(left.length, right.length);
      const aisle = side === -1 ? edge + step * rows : edge - step * rows;
      const positions = [];
      if (center) {
        const x = Math.round((leftEdge + rightEdge - center.w) / 2);
        positions.push([center, x, side === -1 ? edge : edge - center.h, 0, 0]);
      }
      for (const [column, dir] of [
        [left, -1],
        [right, 1],
      ]) {
        for (const [i, s] of column.entries()) {
          const x = dir < 0 ? 6 : width - 6 - s.w;
          const y =
            side === -1 ? aisle - 4 - i * step - s.h : aisle + 4 + i * step;
          positions.push([s, x, y, dir, i]);
        }
      }
      for (const [s, x, y, dir, i] of positions) {
        const r = box(x, y, s.w, s.h);
        if (
          keep.some((q) => overlap(r, q, 3)) ||
          result.some((q) => overlap(r, q, 3)) ||
          anchors.some((p) => contains(r, p.x, p.y, 4)) ||
          x < 4 ||
          x + s.w > width - 4
        ) {
          failed = true;
          break;
        }
        const foot = {
          x: clamp(s.x, r.left + 6, r.right - 6),
          y: side === -1 ? r.bottom : r.top,
        };
        const bends = [];
        if (dir && i > 0) {
          const channel =
            dir < 0 ? leftEdge + 4 + i * 7 : rightEdge - 4 - i * 7;
          if (center && i === rows - 1) {
            const gutter = edge - side * (step - 2);
            foot.x = dir < 0 ? r.right - 8 : r.left + 8;
            bends.push({ x: foot.x, y: gutter }, { x: channel, y: gutter });
          } else {
            foot.x = dir < 0 ? r.right : r.left;
            foot.y = y + s.h / 2;
            bends.push({ x: channel, y: foot.y });
          }
          bends.push({ x: channel, y: aisle - side * 2 });
        }
        const path = [foot, ...bends, s];
        if (
          path.some((p, n) => n && keep.some((q) => cuts(path[n - 1], p, q)))
        ) {
          const alt = connect(s, r, keep, result);
          if (!alt) {
            failed = true;
            break;
          }
          result.push({
            ...r,
            anchor: { ...s, ...alt.target },
            foot: alt.foot,
            dx: x - s.x,
            dy: y - s.y,
          });
        } else
          result.push({
            ...r,
            anchor: s,
            foot,
            bends,
            dx: x - s.x,
            dy: y - s.y,
          });
      }
      if (failed) break;
    }
    if (!failed) return result;
  }
  return null;
}

export function layoutLandmarks(
  sites,
  width,
  height,
  keep,
  previous = new Map(),
  view = "follow",
) {
  const margin = 6,
    gap = width < 510 ? 4 : 6;
  const anchors = sites
    .map((s) => visibleAnchor(s, keep, width, height))
    .filter(Boolean);
  const overview = view !== "follow" && anchors.length > 5;
  const compact = overview
    ? compactOverview(
        anchors.filter((s) => s.id !== "relay_tower"),
        width,
        height,
        keep,
      )
    : null;
  const xmin = Math.min(...anchors.map((p) => p.x)),
    xmax = Math.max(...anchors.map((p) => p.x));
  const ymin = Math.min(...anchors.map((p) => p.y)),
    ymax = Math.max(...anchors.map((p) => p.y));
  const centerX = (xmax + xmin) / 2,
    centerY = (ymax + ymin) / 2;
  // Fan the labels away from the island interior. Allocate the destination
  // first, then give the sites closest to the centre a clear path out.
  const order = anchors
    .slice()
    .sort(
      (a, b) =>
        Number(b.active) - Number(a.active) ||
        Number(a.id === "relay_tower") - Number(b.id === "relay_tower") ||
        (overview ? 1 : -1) *
          (Math.abs(a.x - centerX) - Math.abs(b.x - centerX)) ||
        a.id.localeCompare(b.id),
    );
  // On a roomy canvas keep the names above their roofs. When the roofs
  // are tightly packed, fan the front row out toward the lower edge.
  const crowded = overview && (height < 505 || width < 940);
  const placed = compact || [];
  for (const s of order) {
    if (compact && s.id !== "relay_tower") continue;
    const { w, h, x, y } = s;
    if (w > width - margin * 2 || h > height - margin * 2) continue;
    const prior = previous.get(s.id);
    const lower = crowded && y > centerY;
    const left = x - w / 2;
    const above = lower
      ? Math.max(y + 13, s.bottom + 6)
      : Math.max(margin, Math.min(y - 13, s.top - 6) - h);
    const outer = lower ? ymax + 24 : ymin - h - 19;
    const rightLimit = width - margin - w,
      bottomLimit = height - margin - h;
    const obstacles = [...keep, ...placed];
    const xs = new Set(),
      ys = new Set();
    const addX = (v) => xs.add(Math.round(clamp(v, margin, rightLimit)));
    const addY = (v) => ys.add(Math.round(clamp(v, margin, bottomLimit)));
    if (prior) {
      addX(x + prior.dx);
      addY(y + prior.dy);
    }
    addX(left);
    addY(above);
    if (overview) {
      addX(left + (x - centerX) * 0.6);
      addX(centerX - w / 2);
      addY(outer);
      addY(ymin - h - 8);
      addY(ymax + 8);
      addX(xmin - w - 14);
      addX(xmax + 14);
    }
    for (const sign of [-1, 1]) {
      for (const fraction of [0.28, 0.6, 0.94, 1.35])
        addX(left + fraction * sign * w);
    }
    for (let i = 1; i <= 3; i++) addY(above + (lower ? 1 : -1) * i * (h + gap));
    addY(y - h / 2);
    addY(s.top - h - gap);
    addY(y - h - 8);
    addX(s.left - gap - w);
    addX(s.right + gap);
    addY(y + 12);
    addY(s.bottom + 6);
    for (const r of obstacles) {
      addX(Math.floor(r.left - w - gap));
      addX(Math.ceil(r.right + gap));
      addY(Math.floor(r.top - h - gap));
      addY(Math.ceil(r.bottom + gap));
    }
    addX(margin);
    addX(rightLimit);
    addY(margin);
    addY(bottomLimit);
    let best = null,
      cost = Infinity;
    for (const l of xs)
      for (const t of ys) {
        const dx = Math.abs(l - left),
          dy = Math.abs(t - above);
        const inward = lower ? t < y + 5 : t + h > y - 5;
        let score =
          Math.hypot(dx * 0.83, dy) + (inward ? (overview ? 32 : 57) : 0);
        if (!overview)
          score += Math.max(0, dy - 74) * 1.6 + Math.max(0, dx - 100) * 1.5;
        if (crowded) {
          if (
            t + h > ymin - 7 &&
            t < ymax + 9 &&
            l < xmax + 7 &&
            l + w > xmin - 7
          )
            score += 65;
          if ((x - centerX) * (l + w / 2 - x) < 0)
            score += Math.min(80, dx * 0.65);
        }
        if (prior)
          score += Math.min(
            28,
            Math.hypot(l - x - prior.dx, t - y - prior.dy) * 0.78,
          );
        if (score >= cost) continue;
        const rect = box(l, t, w, h);
        if (obstacles.some((r) => overlap(rect, r, gap))) continue;
        if (contains(rect, x, y, 5)) score += 120;
        if (overlap(s, rect, 1)) score += overview ? 130 : 32;
        if (score >= cost) continue;
        for (const other of anchors) {
          if (other === s) continue;
          if (overview && !crowded && overlap(rect, other, 2)) score += 68;
          if (contains(rect, other.x, other.y, 7)) score += 230;
          else if (contains(rect, other.x, (other.top + other.bottom) / 2, 2))
            score += 44;
        }
        if (score >= cost) continue;
        for (const mark of placed) {
          if (cuts(mark.anchor, mark.foot, rect))
            score += mark.anchor.active ? 480 : 205;
        }
        if (score >= cost) continue;
        const connection = connect(s, rect, keep, placed);
        score += connection?.cost ?? (s.covered ? 0 : 500);
        if (s.id === "relay_tower" && score > 195) continue;
        if (score < cost) {
          cost = score;
          best = {
            ...rect,
            anchor: connection ? { ...s, ...connection.target } : s,
            foot: connection?.foot ?? s,
            blocked: !connection,
            dx: l - x,
            dy: t - y,
          };
        }
      }
    // Do not leave an unconnected name floating beside a different building.
    if (best && (s.active || !best.blocked)) placed.push(best);
  }
  return placed;
}

const ns = "http://www.w3.org/2000/svg";
function svg(tag, cls) {
  const el = document.createElementNS(ns, tag);
  el.setAttribute("class", cls);
  return el;
}
function tagFor(site, holder, lines) {
  const caption = document.createElement("span");
  caption.className = "site-tag";
  caption.dataset.site = site.id;
  const pin = svg("svg", "destination-pin");
  pin.setAttribute("viewBox", "0 0 20 24");
  pin.setAttribute("aria-hidden", "true");
  const shape = svg("path", "pin-shape");
  shape.setAttribute("fill-rule", "evenodd");
  shape.setAttribute(
    "d",
    "M10 1a9 9 0 0 0-9 9c0 5 9 13 9 13s9-8 9-13a9 9 0 0 0-9-9Zm0 5a4 4 0 1 1 0 8 4 4 0 0 1 0-8Z",
  );
  pin.append(shape);
  caption.append(pin, document.createTextNode(site.name));
  const group = svg("g", "connector"),
    outline = svg("path", "outline"),
    stroke = svg("path", "stem"),
    dot = svg("circle", "anchor");
  group.append(outline, stroke, dot);
  lines.append(group);
  holder.append(caption);
  return { caption, group, dot, stroke, outline };
}

export function createLandmarks(field, holder) {
  const lines = svg("svg", "site-connectors");
  lines.setAttribute("aria-hidden", "true");
  holder.append(lines);
  const tags = new Map();
  const controls = Array.from(
    field.querySelectorAll(".glass,.timer,#watermark"),
  );
  let previous = new Map(),
    stamp = "",
    needsMeasure = true,
    mode = "";
  const resized = new ResizeObserver(() => {
    needsMeasure = true;
  });
  [field, ...controls].forEach((el) => resized.observe(el));
  document.fonts?.ready.then(() => {
    needsMeasure = true;
  });
  let fixed = [];
  function draw(viewer, bubble) {
    const width = field.clientWidth,
      height = field.clientHeight;
    if (!width || !height || !viewer?.getLandmarkFrame) return;
    const frame = viewer.getLandmarkFrame({ width, height });
    if (!frame) return;
    const { sites, station, agent, view } = frame;
    const camera = view + "/" + station;
    if (mode !== camera) {
      previous.clear();
      needsMeasure = true;
      mode = camera;
    }
    if (needsMeasure) {
      fixed = controls
        .filter((el) => el.offsetWidth && el.offsetHeight)
        .map((el) =>
          box(el.offsetLeft, el.offsetTop, el.offsetWidth, el.offsetHeight),
        );
    }
    const keep = fixed.slice();
    if (agent) keep.push(agent);
    if (bubble) keep.push(bubble);
    const token = [
      mode,
      width,
      height,
      ...keep.flatMap((r) =>
        [r.left, r.top, r.right, r.bottom].map(Math.round),
      ),
      ...sites.flatMap((s) => [
        s.id,
        Math.round(s.x),
        Math.round(s.y),
        Math.round(s.top),
      ]),
    ].join("/");
    if (stamp === token && !needsMeasure) return;
    stamp = token;
    for (const site of sites) {
      if (!tags.has(site.id)) {
        tags.set(site.id, tagFor(site, holder, lines));
        needsMeasure = true;
      }
      const tag = tags.get(site.id);
      if (!previous.has(site.id)) needsMeasure = true;
      if (tag.active !== site.active) {
        tag.active = site.active;
        tag.caption.dataset.active = tag.group.dataset.active = String(
          site.active,
        );
        tag.caption.setAttribute("role", "img");
        tag.caption.setAttribute(
          "aria-label",
          (site.active ? "Destination · " : "") + site.name,
        );
        tag.dot.setAttribute("r", site.active ? "4.5" : "3");
        needsMeasure = true;
      }
    }
    for (const site of sites) {
      const tag = tags.get(site.id);
      if (needsMeasure) {
        const rect = tag.caption.getBoundingClientRect();
        tag.w = Math.ceil(rect.width);
        tag.h = Math.ceil(rect.height);
      }
      site.w = tag.w;
      site.h = tag.h;
    }
    needsMeasure = false;
    const placed = layoutLandmarks(sites, width, height, keep, previous, view);
    holder.toggleAttribute(
      "data-located",
      placed.some((l) => l.anchor.active),
    );
    const map = new Map(placed.map((r) => [r.anchor.id, r]));
    for (const [id, tag] of tags) {
      const loc = map.get(id);
      tag.caption.style.visibility = loc ? "visible" : "hidden";
      tag.group.style.visibility = loc && !loc.blocked ? "visible" : "hidden";
      if (!loc) continue;
      tag.caption.style.transform =
        "translate(" + loc.left + "px," + loc.top + "px)";
      const mark =
        "M" +
        Math.round(loc.foot.x) +
        " " +
        Math.round(loc.foot.y) +
        (loc.bends || [])
          .map((p) => "L" + Math.round(p.x) + " " + Math.round(p.y))
          .join("") +
        "L" +
        Math.round(loc.anchor.x) +
        " " +
        Math.round(loc.anchor.y);
      tag.outline.setAttribute("d", mark);
      tag.stroke.setAttribute("d", mark);
      tag.dot.setAttribute("cx", Math.round(loc.anchor.x));
      tag.dot.setAttribute("cy", Math.round(loc.anchor.y));
    }
    previous = map;
  }
  return {
    draw,
    dispose() {
      resized.disconnect();
      holder.replaceChildren();
    },
  };
}
