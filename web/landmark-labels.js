// Screen-space labels for the spectator and recorded highlights.
// Only pixel coordinates and published place names cross this boundary.
import { SITES } from "./world.js";

const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const overlaps = (a, b, gap = 4) =>
  a.x < b.x + b.w + gap &&
  a.x + a.w + gap > b.x &&
  a.y < b.y + b.h + gap &&
  a.y + a.h + gap > b.y;

export function landmarkAnchors(outposts, dish) {
  const list = Object.entries(outposts).map(([id, { bounds, group }]) => {
    const top = group.position.clone();
    top.y += bounds.max.y;
    const base = group.position.clone();
    base.y += (bounds.min.y + bounds.max.y) / 2;
    return { id, name: SITES[id].name, top, base };
  });
  // This visible landmark is scenery, never a new station or travel target.
  if (dish?.parent) {
    const top = dish.position.clone().add(dish.parent.position);
    top.y += 0.6;
    const base = top.clone();
    base.y -= 1;
    list.push({ id: "tower", name: "Relay tower", top, base });
  }
  return list;
}

export function projectLandmarks(anchors, camera, rect, highlights) {
  const points = [];
  for (const { id, name, top, base } of anchors) {
    const a = top.clone().project(camera);
    const b = base.clone().project(camera);
    if (![a.y, a.z, b.x, b.y, b.z].every(Number.isFinite)) continue;
    if (b.z < -1 || b.z > 1 || Math.abs(b.x) > 1 || b.y > 1 || a.y < -1) continue;
    const x = rect.x + ((b.x + 1) * rect.w) / 2;
    const y = rect.y + clamp(((1 - a.y) * rect.h) / 2, 0, rect.h);
    const mid = rect.y + clamp(((1 - b.y) * rect.h) / 2, 0, rect.h);
    points.push({ id, name, x, y, mid, color: highlights[id] });
  }
  return points;
}

// Prefer a short vertical leader. Move to a neighboring column or row when
// buildings line up. Retain an earlier offset while the camera is moving.
export function placeLandmarks(points, limits, blocked = [], previous = []) {
  const result = [],
    occupied = [...blocked];
  const left = limits.x + 5,
    right = limits.x + limits.w - 5;
  const top = limits.y + 5,
    bottom = limits.y + limits.h - 5;
  const order = [...points].sort(
    (a, b) =>
      Number(!!b.color) - Number(!!a.color) ||
      (a.id === "tower") - (b.id === "tower") ||
      a.y - b.y ||
      a.x - b.x,
  );
  for (const p of order) {
    const { w, h } = p;
    if (w > right - left || h > bottom - top) continue;
    const prior = previous.find((r) => r.id === p.id && r.w === w);
    const rowY = clamp(p.y - h - 13, top, bottom - h);
    let best,
      score = Infinity;
    function consider(dx, dy, bonus = 0) {
      const x = Math.round(clamp(p.x - w / 2 + dx, left, right - w));
      const y = Math.round(clamp(rowY + dy, top, bottom - h));
      const cost =
        Math.abs(x + w / 2 - p.x) * 0.7 + Math.abs(y - rowY) + (y > rowY + 1 ? 53 : 0) + bonus;
      if (cost >= score) return;
      const b = { x, y, w, h };
      if (occupied.some((other) => overlaps(b, other))) return;
      const covering = points.some(
        (other) =>
          other.id !== p.id &&
          other.x > x - 3 &&
          other.x < x + w + 3 &&
          other.y > y - 2 &&
          other.y < y + h + 2,
      );
      if (covering && !p.color && cost + 35 >= score) return;
      score = cost + (covering && !p.color ? 35 : 0);
      best = {
        ...p,
        ...b,
        ax: p.x,
        ay: clamp(Math.max(p.y, Math.min(p.mid ?? p.y, top + h + 11)), top, bottom),
        dx,
        dy,
      };
    }
    if (prior) consider(prior.dx, prior.dy, -33);
    for (const row of [0, -1, -2, 1, -3, 2, -4, 3, 4, -5, 5]) {
      if (score < Math.abs(row) * (h + 4) - 1) break;
      for (const col of [0, -0.25, 0.25, -0.5, 0.5, -0.8, 0.8, -1.1, 1.1, -1.4, 1.4]) {
        consider(col * w, row * (h + 5));
      }
    }
    if (!best) {
      for (let y = top; y <= bottom - h; y += 5)
        for (let x = left; x <= right - w; x += 8) consider(x + w / 2 - p.x, y - rowY);
    }
    if (best) {
      result.push(best);
      occupied.push(best);
    }
  }
  return result;
}

// Tall screens have room for two short columns on either side of the map.
// Split by projected depth first so the north and south rows keep short leaders.
export function portraitLabels(points, bounds, blocked) {
  const { x, y, w, h } = bounds;
  if (h <= w * 1.25 || points.length < 10) return null;
  const top = Math.max(
    y + 6,
    ...blocked.filter((b) => b.y < y + h * 0.25).map((b) => b.y + b.h + 6),
  );
  const bottom = Math.min(
    y + h - 6,
    ...blocked.filter((b) => b.y > y + h * 0.78).map((b) => b.y - 6),
  );
  const sorted = [...points].sort((a, b) => a.y - b.y);
  const half = Math.ceil(sorted.length / 2);
  const boxes = [];
  for (const [bank, sites] of [sorted.slice(0, half), sorted.slice(half)].entries()) {
    sites.sort((a, b) => a.x - b.x);
    const n = Math.ceil(sites.length / 2);
    for (const [col, column] of [sites.slice(0, n), sites.slice(n)].entries()) {
      column.sort((a, b) => a.y - b.y || a.x - b.x);
      const length = column.reduce((sum, r) => sum + r.h + 4, -4);
      const ideal = bank
        ? Math.max(...column.map((r) => r.y)) + 13
        : Math.min(...column.map((r) => r.y)) - length - 14;
      let yy = bank
        ? Math.min(bottom - length, Math.max(y + h * 0.66, ideal))
        : Math.max(top, Math.min(y + h * 0.36 - length, ideal));
      for (const p of column) {
        const bw = Math.min(p.w, w / 2 - 9);
        const xx = clamp(p.x - bw / 2, x + (col * w) / 2 + 5, x + ((col + 1) * w) / 2 - bw - 5);
        const box = {
          ...p,
          x: Math.round(xx),
          y: Math.round(yy),
          w: bw,
          ax: p.x,
          ay: p.y,
          dx: 0,
          dy: 0,
        };
        if ([...blocked, ...boxes].some((v) => overlaps(box, v, 3))) return null;
        boxes.push(box);
        yy += p.h + 4;
      }
    }
  }
  return boxes;
}

export function drawLandmarks(ctx, points, bounds, blocked, previous, options = {}) {
  const { font = "system-ui", size = 14, active = size + 2 } = options;
  const measured = points.map((p) => {
    const px = p.color ? active : size;
    const face = (p.color ? "700 " : "600 ") + px + "px " + font;
    ctx.font = face;
    const w = Math.ceil(ctx.measureText(p.name).width) + Math.ceil(px * 1.23);
    return { ...p, w, h: Math.ceil(px * 1.64), face };
  });
  const boxes =
    portraitLabels(measured, bounds, blocked) ??
    placeLandmarks(measured, bounds, blocked, previous);
  ctx.save();
  ctx.lineCap = "round";
  for (const { x, y, w, h, ax, ay, color } of boxes) {
    if (ax >= x && ax <= x + w && ay >= y && ay <= y + h) continue;
    const endX = clamp(ax, x + 9, x + w - 9),
      endY = clamp(ay, y + 2, y + h - 2);
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(endX, endY);
    ctx.strokeStyle = "#092128bc";
    ctx.lineWidth = color ? 4 : 3;
    ctx.stroke();
    ctx.strokeStyle = color || "#f7fcfc";
    ctx.lineWidth = color ? 2 : 1.3;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(ax, ay, color ? 4 : 2.5, 0, Math.PI * 2);
    ctx.fillStyle = color || "#f7fcfc";
    ctx.fill();
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = "#0c2225";
    ctx.stroke();
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (const { x, y, w, h, color, name, face } of boxes) {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 6);
    ctx.fillStyle = color || "#10232bee";
    ctx.fill();
    ctx.lineWidth = color ? 2 : 1;
    ctx.strokeStyle = color ? "#081e26" : "#c4dadbd9";
    ctx.stroke();
    ctx.fillStyle = color ? "#0b1c23" : "#fcffff";
    ctx.font = face;
    ctx.fillText(name, x + w / 2, y + h / 2 + 0.7, w - 10);
  }
  ctx.restore();
  return boxes;
}
