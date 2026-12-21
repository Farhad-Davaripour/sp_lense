import test from "node:test";
import assert from "node:assert/strict";
import { Vector3, PerspectiveCamera } from "./vendor/three/three.module.min.js";
import { SITES } from "./world.js";
import {
  landmarkAnchors,
  projectLandmarks,
  placeLandmarks,
  portraitLabels,
} from "./landmark-labels.js";

const collide = (a, b) =>
  a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;

test("roof anchors retain all 12 published names and never move a building", () => {
  const outposts = Object.fromEntries(
    Object.keys(SITES).map((id, i) => [
      id,
      {
        group: { position: new Vector3(i, 1, 0) },
        bounds: { min: { y: 0 }, max: { y: 2 } },
      },
    ]),
  );
  const anchors = landmarkAnchors(outposts, {
    position: new Vector3(0, 5, 0),
    parent: { position: new Vector3(-2, 0, 1) },
  });
  assert.equal(anchors.length, 13);
  assert.equal(anchors.at(-1).name, "Relay tower");
  assert.equal(SITES.tower, undefined);
  for (const p of anchors.slice(0, -1)) {
    assert.equal(p.name, SITES[p.id].name);
    assert.equal(outposts[p.id].group.position.y, 1);
    assert.equal(p.top.y, 3);
  }
});

test("ignore sites behind the camera and preserve a cropped roof's visible facade", () => {
  const camera = new PerspectiveCamera(40, 1, 0.1, 120);
  camera.updateMatrixWorld();
  const markers = [-5, 5, -200].map((z, i) => ({
    id: "site" + i,
    name: "Site " + i,
    base: new Vector3(0, 0, z),
    top: new Vector3(0, 3, z),
  }));
  const seen = projectLandmarks(
    markers,
    camera,
    { x: 0, y: 10, w: 380, h: 380 },
    { site0: "gold" },
  );
  assert.equal(seen.length, 1);
  assert.equal(seen[0].color, "gold");
  assert.equal(seen[0].y, 10);
});

for (const [w, h] of [
  [268, 505],
  [338, 600],
  [468, 490],
  [830, 538],
  [1280, 471],
]) {
  test("map names avoid the agent, caption and camera controls at " + w + "px", () => {
    const bounds = { x: 0, y: 0, w, h };
    const blocked = [
      { x: 0, y: 0, w, h: w < 670 ? 111 : 82 },
      { x: w / 2 - 21, y: h * 0.5 - 22, w: 42, h: 44 },
      { x: 0, y: h - 50, w, h: 50 },
    ];
    const size = w < 510 ? 12 : w < 960 ? 14 : 17;
    const entries = [...Object.values(SITES).map((v) => v.name), "Relay tower"];
    let prev = [];
    for (let k = 0; k < entries.length; k++) {
      const points = entries.map((name, i) => ({
        name,
        id: "p" + i,
        x: w * (0.22 + 0.099 * (i % 7)),
        y: h * (i < 7 ? 0.389 : 0.636),
        w: Math.ceil((size + (k === i ? 3 : 0)) * (1.25 + name.length * 0.5)),
        h: k === i ? 28 : 22,
        color: k === i ? "teal" : null,
      }));
      const boxes = placeLandmarks(points, bounds, blocked, prev);
      assert.equal(boxes[0].name, entries[k]);
      assert.equal(new Set(boxes.map((b) => b.id)).size, entries.length);
      const avoid = [...blocked];
      for (const b of boxes) {
        assert.ok(b.x >= 0 && b.y >= 0 && b.x + b.w <= w && b.y + b.h <= h);
        assert.ok(!avoid.some((v) => collide(v, b)));
        avoid.push(b);
      }
      prev = boxes;
    }
  });
}

test("portrait layout keeps the map center clear and all labels inside both columns", () => {
  for (const w of [268, 282, 338]) {
    const h = 540,
      limits = { x: 0, y: 0, w, h };
    const blocked = [
      { x: 0, y: 0, w, h: 112 },
      { x: 0, y: h - 50, w, h: 50 },
      { x: w * 0.5 - 15, y: h * 0.5 - 15, w: 30, h: 31 },
    ];
    const points = Object.keys(SITES).map((id, i) => ({
      id,
      name: SITES[id].name,
      x: w * (0.2 + 0.093 * (i % 7)),
      y: i < 7 ? 218 : 350,
      w: 143,
      h: i === 3 ? 26 : 20,
      color: i === 3 ? "teal" : null,
    }));
    points.push({ id: "tower", name: "Relay tower", x: w * 0.28, y: 249, w: 95, h: 20 });
    const placed = portraitLabels(points, limits, blocked);
    assert.equal(placed.length, 13);
    const used = [...blocked];
    for (const box of placed) {
      assert.ok(box.x >= 0 && box.y >= 0 && box.x + box.w <= w && box.y + box.h <= h);
      assert.ok(!used.some((b) => collide(box, b)));
      assert.ok(box.y + box.h < h * 0.47 || box.y > h * 0.53);
      used.push(box);
    }
    assert.equal(placed.find((p) => p.id === points[3].id).color, "teal");
    assert.equal(portraitLabels(points, { x: 0, y: 0, w: 960, h: 490 }, blocked), null);
  }
});
