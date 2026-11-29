import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoadTraveler } from "./roads.js";
import { SITES, canonicalSite } from "./world.js";
import { createSoftwareRenderer } from "./software-view.js";
import { ROAD_GRAPH } from "./road-layout.js";
import { addCoast } from "./coast.js";
export { ROAD_GRAPH } from "./road-layout.js";

// The scene is deliberately self-contained: geometry, labels and lighting are
// generated locally, and the public page never needs a model or texture URL.
const TAU = Math.PI * 2;
const GROUND_Y = 0.52;
const INITIAL_CAMERA = new THREE.Vector3(11.9, 10.4, 16.4);
const INITIAL_TARGET = new THREE.Vector3(0, 1.0, 0);

function randomFrom(seed) {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function material(color, extra = {}) {
  return new THREE.MeshStandardMaterial({
    color,
    roughness: 0.76,
    metalness: 0.08,
    ...extra,
  });
}

function box(parent, size, position, mat, cast = true) {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(...size), mat);
  mesh.position.set(...position);
  mesh.castShadow = cast;
  mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

function cylinder(
  parent,
  radiusTop,
  radiusBottom,
  height,
  position,
  mat,
  segments = 12,
) {
  const mesh = new THREE.Mesh(
    new THREE.CylinderGeometry(radiusTop, radiusBottom, height, segments),
    mat,
  );
  mesh.position.set(...position);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

function beam(parent, from, to, radius, mat, segments = 7) {
  const a = new THREE.Vector3(...from);
  const b = new THREE.Vector3(...to);
  const mesh = new THREE.Mesh(
    new THREE.CylinderGeometry(radius, radius, a.distanceTo(b), segments),
    mat,
  );
  mesh.position.copy(a).add(b).multiplyScalar(0.5);
  mesh.quaternion.setFromUnitVectors(
    new THREE.Vector3(0, 1, 0),
    b.sub(a).normalize(),
  );
  mesh.castShadow = true;
  parent.add(mesh);
  return mesh;
}

function makeLabel(title, detail) {
  const canvas = document.createElement("canvas");
  canvas.width = 512;
  canvas.height = 142;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgba(27, 47, 48, .88)";
  ctx.beginPath();
  ctx.roundRect(8, 10, 496, 122, 20);
  ctx.fill();
  ctx.strokeStyle = "rgba(190, 222, 213, .44)";
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.fillStyle = "#e8f1eb";
  ctx.font = "600 35px ui-sans-serif, system-ui, sans-serif";
  ctx.fillText(title, 35, 63);
  ctx.fillStyle = "#b4cfc8";
  ctx.font = "500 22px ui-sans-serif, system-ui, sans-serif";
  ctx.fillText(detail, 35, 101);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  const sprite = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: texture,
      transparent: true,
      depthWrite: false,
    }),
  );
  sprite.scale.set(2.65, 0.74, 1);
  return sprite;
}

function ringLine(parent, points, color, opacity = 0.5) {
  const geometry = new THREE.BufferGeometry().setFromPoints(points);
  const line = new THREE.LineLoop(
    geometry,
    new THREE.LineBasicMaterial({
      color,
      transparent: true,
      opacity,
      depthWrite: false,
    }),
  );
  parent.add(line);
  return line;
}

function ribbon(parent, coordinates, width, color, heightOffset = 0.045) {
  // Straight edges are critical: RoadTraveler travels on the same centerline.
  const [start, finish] = coordinates;
  const a = new THREE.Vector3(start[0], GROUND_Y + heightOffset, start[1]);
  const b = new THREE.Vector3(finish[0], GROUND_Y + heightOffset, finish[1]);
  const direction = b.clone().sub(a).normalize();
  const normal = new THREE.Vector3(-direction.z, 0, direction.x);
  const vertices = [];
  for (const p of [a, b]) {
    const half = width * 0.5;
    vertices.push(p.x + normal.x * half, p.y, p.z + normal.z * half);
    vertices.push(p.x - normal.x * half, p.y, p.z - normal.z * half);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute(
    "position",
    new THREE.Float32BufferAttribute(vertices, 3),
  );
  geometry.setIndex([0, 1, 2, 1, 3, 2]);
  geometry.computeVertexNormals();
  const mesh = new THREE.Mesh(
    geometry,
    material(color, { roughness: 1, side: THREE.DoubleSide }),
  );
  mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

function addIceFloe(parent, x, z, radius, seed) {
  const rng = randomFrom(seed);
  const n = 7;
  const top = [];
  const side = [];
  for (let i = 0; i < n; i += 1) {
    const a = (TAU * i) / n;
    const r = radius * (0.72 + rng() * 0.38);
    top.push(
      new THREE.Vector3(
        x + Math.cos(a) * r,
        -1.235 + rng() * 0.025,
        z + Math.sin(a) * r * 0.68,
      ),
    );
  }
  const topVertices = [];
  for (let i = 0; i < n; i += 1) {
    const a = top[i];
    const b = top[(i + 1) % n];
    topVertices.push(x, -1.215, z, a.x, a.y, a.z, b.x, b.y, b.z);
    side.push(a.x, a.y, a.z, b.x, b.y, b.z, a.x, -1.29, a.z);
    side.push(b.x, b.y, b.z, b.x, -1.29, b.z, a.x, -1.29, a.z);
  }
  const topGeometry = new THREE.BufferGeometry();
  topGeometry.setAttribute(
    "position",
    new THREE.Float32BufferAttribute(topVertices, 3),
  );
  topGeometry.computeVertexNormals();
  parent.add(
    new THREE.Mesh(
      topGeometry,
      material(0xecf4e9, { side: THREE.DoubleSide, roughness: 0.48 }),
    ),
  );
  const sideGeometry = new THREE.BufferGeometry();
  sideGeometry.setAttribute(
    "position",
    new THREE.Float32BufferAttribute(side, 3),
  );
  sideGeometry.computeVertexNormals();
  parent.add(
    new THREE.Mesh(
      sideGeometry,
      material(0xaec9c7, { side: THREE.DoubleSide, roughness: 0.42 }),
    ),
  );
}

function makeIsland(parent) {
  const rng = randomFrom(70321);
  const count = 48;
  const radii = [];
  for (let i = 0; i < count; i += 1) {
    const a = (TAU * i) / count;
    radii.push(
      1 +
        0.045 * Math.sin(3 * a + 0.5) +
        0.037 * Math.sin(7 * a - 0.4) +
        (rng() - 0.5) * 0.045,
    );
  }
  const levels = [
    { y: -1.23, scale: 0.78, color: 0x21343c },
    { y: -1.08, scale: 0.88, color: 0x294047 },
    { y: -0.77, scale: 0.96, color: 0x34474a },
    { y: -0.47, scale: 1.0, color: 0x1f343b },
    { y: -0.17, scale: 0.98, color: 0x3b5153 },
    { y: 0.2, scale: 0.945, color: 0x263d43 },
    { y: 0.38, scale: 0.91, color: 0x4c6767 },
    { y: 0.48, scale: 0.895, color: 0xdbe9e1 },
  ];
  const ringAt = (level, index) => {
    const a = (TAU * index) / count;
    const warp = radii[index % count];
    return new THREE.Vector3(
      Math.cos(a) * 9.25 * level.scale * warp,
      level.y + Math.sin(a * 5 + level.y) * 0.032,
      Math.sin(a) * 6.36 * level.scale * warp,
    );
  };

  const vertices = [];
  const colors = [];
  for (let band = 0; band < levels.length - 1; band += 1) {
    const base = new THREE.Color(levels[band].color);
    const upper = new THREE.Color(levels[band + 1].color);
    for (let i = 0; i < count; i += 1) {
      const a = ringAt(levels[band], i);
      const b = ringAt(levels[band], (i + 1) % count);
      const c = ringAt(levels[band + 1], i);
      const d = ringAt(levels[band + 1], (i + 1) % count);
      const shade = 0.78 + rng() * 0.36;
      const bottomColor = base.clone().multiplyScalar(shade);
      const topColor = upper.clone().multiplyScalar(shade);
      for (const [p, color] of [
        [a, bottomColor],
        [b, bottomColor],
        [c, topColor],
        [b, bottomColor],
        [d, topColor],
        [c, topColor],
      ]) {
        vertices.push(p.x, p.y, p.z);
        colors.push(color.r, color.g, color.b);
      }
    }
  }
  const cliffs = new THREE.BufferGeometry();
  cliffs.setAttribute(
    "position",
    new THREE.Float32BufferAttribute(vertices, 3),
  );
  cliffs.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  cliffs.computeVertexNormals();
  const cliffMesh = new THREE.Mesh(
    cliffs,
    material(0xffffff, {
      vertexColors: true,
      flatShading: true,
      roughness: 0.98,
      side: THREE.DoubleSide,
    }),
  );
  cliffMesh.castShadow = true;
  cliffMesh.receiveShadow = true;
  parent.add(cliffMesh);

  for (const band of [1, 2, 3, 4, 5]) {
    const points = [];
    for (let i = 0; i < count; i += 1) {
      const point = ringAt(levels[band], i);
      point.y += 0.012;
      points.push(point);
    }
    ringLine(
      parent,
      points,
      band % 2 ? 0x14272e : 0x8fa2a0,
      band % 2 ? 0.44 : 0.28,
    );
  }

  const snowVertices = [];
  const snowColors = [];
  const center = new THREE.Vector3(0, 0.505, 0);
  for (let i = 0; i < count; i += 1) {
    const a = ringAt(levels[levels.length - 1], i);
    const b = ringAt(levels[levels.length - 1], (i + 1) % count);
    const tint = new THREE.Color(i % 3 === 0 ? 0xeaf2e8 : 0xdceae1);
    for (const p of [center, a, b]) {
      snowVertices.push(p.x, p.y, p.z);
      snowColors.push(tint.r, tint.g, tint.b);
    }
  }
  const snow = new THREE.BufferGeometry();
  snow.setAttribute(
    "position",
    new THREE.Float32BufferAttribute(snowVertices, 3),
  );
  snow.setAttribute("color", new THREE.Float32BufferAttribute(snowColors, 3));
  snow.computeVertexNormals();
  const snowMesh = new THREE.Mesh(
    snow,
    material(0xffffff, {
      vertexColors: true,
      roughness: 0.93,
      side: THREE.DoubleSide,
    }),
  );
  snowMesh.receiveShadow = true;
  snowMesh.castShadow = true;
  parent.add(snowMesh);

  const flecks = [
    [-2.5, 4.6, 1.45, 0.36],
    [6.55, -2.9, 1.2, 0.32],
    [-6.8, -3.6, 0.9, 0.35],
    [4.7, 4.2, 0.9, 0.28],
    [-0.4, -4.4, 0.92, 0.21],
    [7.4, 1.6, 0.65, 0.27],
  ];
  const snowDrift = material(0xf3f6ed, { roughness: 0.97 });
  for (const [x, z, sx, sz] of flecks) {
    const mound = new THREE.Mesh(new THREE.SphereGeometry(1, 16, 8), snowDrift);
    mound.scale.set(sx, 0.13, sz);
    mound.position.set(x, 0.51, z);
    mound.receiveShadow = true;
    parent.add(mound);
  }

  const floes = [
    [-11.3, -3.8, 0.66],
    [-10.8, 3.7, 0.85],
    [-8.5, 6.0, 0.55],
    [-4.1, 7.6, 0.9],
    [-0.5, 8.1, 0.68],
    [4.2, 7.0, 0.74],
    [9.3, 5.1, 0.98],
    [11.7, 2.3, 0.52],
    [11.5, -2.5, 0.82],
    [8.5, -5.6, 0.55],
    [4.8, -7.1, 0.74],
    [-0.5, -8.4, 0.85],
    [-5.0, -7.0, 0.55],
    [-8.6, -5.3, 0.74],
    [12.5, -0.1, 0.42],
  ];
  floes.forEach(([x, z, radius], i) =>
    addIceFloe(parent, x, z, radius, 100 + i * 17),
  );
}

function makePine(parent, x, z, scale = 1) {
  const group = new THREE.Group();
  group.position.set(x, GROUND_Y, z);
  group.scale.setScalar(scale);
  parent.add(group);
  const bark = material(0x425556, { roughness: 1 });
  const needle = material(0x386563, { roughness: 1 });
  const deepNeedle = material(0x2c5759, { roughness: 1 });
  const snow = material(0xdcece4, { roughness: 1 });
  cylinder(group, 0.065, 0.085, 0.43, [0, 0.26, 0], bark, 7);
  for (const [y, radius, height, tone] of [
    [0.55, 0.49, 0.74, deepNeedle],
    [0.88, 0.4, 0.7, needle],
    [1.2, 0.31, 0.64, deepNeedle],
  ]) {
    const cone = new THREE.Mesh(
      new THREE.ConeGeometry(radius, height, 7),
      tone,
    );
    cone.position.y = y;
    cone.castShadow = true;
    group.add(cone);
    const cap = new THREE.Mesh(
      new THREE.ConeGeometry(radius * 0.58, height * 0.29, 7),
      snow,
    );
    cap.position.y = y + height * 0.38;
    cap.castShadow = true;
    group.add(cap);
  }
  return group;
}

function makeDish(parent) {
  const dish = new THREE.Group();
  parent.add(dish);
  const vertices = [];
  const indices = [];
  const rings = 7;
  const segments = 32;
  for (let r = 0; r <= rings; r += 1) {
    const radius = (r / rings) * 1.02;
    const depth = 0.33 * (radius / 1.02) ** 2;
    for (let i = 0; i <= segments; i += 1) {
      const a = (TAU * i) / segments;
      vertices.push(Math.cos(a) * radius, Math.sin(a) * radius, depth);
    }
  }
  for (let r = 0; r < rings; r += 1) {
    for (let i = 0; i < segments; i += 1) {
      const a = r * (segments + 1) + i;
      const b = a + segments + 1;
      indices.push(a, b, a + 1, a + 1, b, b + 1);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute(
    "position",
    new THREE.Float32BufferAttribute(vertices, 3),
  );
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  const face = new THREE.Mesh(
    geometry,
    material(0xe7eee5, {
      side: THREE.DoubleSide,
      metalness: 0.34,
      roughness: 0.38,
    }),
  );
  face.castShadow = true;
  dish.add(face);
  const amber = material(0xf4b266, {
    emissive: 0xe59747,
    emissiveIntensity: 1.35,
    metalness: 0.17,
    roughness: 0.32,
  });
  const rim = new THREE.Mesh(
    new THREE.TorusGeometry(1.02, 0.042, 8, 40),
    amber,
  );
  rim.position.z = 0.33;
  dish.add(rim);
  for (let i = 0; i < 8; i += 1) {
    const a = (TAU * i) / 8;
    beam(
      dish,
      [0, 0, 0.016],
      [Math.cos(a), Math.sin(a), 0.33],
      0.013,
      material(0x82999a, { metalness: 0.55 }),
    );
  }
  beam(
    dish,
    [0, 0, 0.03],
    [0, 0, 0.76],
    0.035,
    material(0x607a7c, { metalness: 0.5 }),
  );
  const receiver = new THREE.Mesh(
    new THREE.SphereGeometry(0.095, 12, 8),
    amber,
  );
  receiver.position.z = 0.77;
  dish.add(receiver);
  const light = new THREE.PointLight(0xffbf75, 1.9, 5, 2);
  light.position.set(0, 0, 0.58);
  dish.add(light);
  return dish;
}

function makeTower(parent) {
  const group = new THREE.Group();
  group.position.set(-6.58, GROUND_Y, -1.03);
  parent.add(group);
  const steel = material(0x526d70, { metalness: 0.63, roughness: 0.45 });
  const steelLight = material(0x8ca1a0, { metalness: 0.6, roughness: 0.43 });
  const amber = material(0xf6bf74, {
    emissive: 0xf3a753,
    emissiveIntensity: 1.65,
  });
  box(group, [1.8, 0.17, 1.8], [0, 0.09, 0], material(0x55676b));
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      beam(
        group,
        [sx * 0.64, 0.12, sz * 0.64],
        [sx * 0.22, 4.35, sz * 0.22],
        0.045,
        steel,
      );
    }
  }
  for (const y of [0.9, 1.8, 2.7, 3.6, 4.3]) {
    const f = 0.64 - (y / 4.35) * 0.42;
    for (const sx of [-1, 1]) {
      beam(group, [sx * f, y, -f], [sx * f, y, f], 0.027, steelLight);
    }
    for (const sz of [-1, 1]) {
      beam(group, [-f, y, sz * f], [f, y, sz * f], 0.027, steelLight);
    }
  }
  for (const y of [0.28, 1.2, 2.1, 3.0]) {
    const f0 = 0.64 - (y / 4.35) * 0.42;
    const f1 = 0.64 - ((y + 0.9) / 4.35) * 0.42;
    beam(group, [-f0, y, f0], [f1, y + 0.9, f1], 0.026, steel);
    beam(group, [f0, y, -f0], [-f1, y + 0.9, -f1], 0.026, steel);
  }
  box(group, [0.82, 0.12, 0.82], [0, 4.39, 0], steelLight);
  cylinder(group, 0.038, 0.038, 1.7, [0, 5.28, 0], steelLight);
  const beacon = new THREE.Mesh(new THREE.SphereGeometry(0.1, 12, 8), amber);
  beacon.position.y = 6.15;
  group.add(beacon);
  const dish = makeDish(group);
  dish.position.set(0, 4.94, 0.04);
  dish.rotation.set(-0.15, 0.42, 0.08);
  return dish;
}

function makeBuilding(parent, config) {
  const { x, z, w, d, h, title, detail, tone } = config;
  const group = new THREE.Group();
  group.position.set(x, GROUND_Y, z);
  parent.add(group);
  const wall = material(tone, { roughness: 0.57, metalness: 0.37 });
  const accent = material(0x719293, { roughness: 0.5, metalness: 0.45 });
  const dark = material(0x3d5559, { roughness: 0.59, metalness: 0.43 });
  const lit = material(0xffbe75, {
    emissive: 0xe69349,
    emissiveIntensity: 1.9,
    roughness: 0.34,
  });
  box(group, [w + 0.48, 0.17, d + 0.48], [0, 0.07, 0], material(0x7d9390));
  box(group, [w, h, d], [0, h / 2 + 0.15, 0], wall);
  box(group, [w + 0.22, 0.18, d + 0.22], [0, h + 0.24, 0], dark);
  box(group, [w + 0.12, 0.04, d + 0.12], [0, h + 0.355, 0], accent, false);
  const roofSnow = material(0xe4eee5, { roughness: 0.94 });
  box(
    group,
    [w * 0.36, 0.035, d * 0.32],
    [-w * 0.23, h + 0.384, -d * 0.22],
    roofSnow,
    false,
  );
  box(
    group,
    [w * 0.24, 0.028, d * 0.18],
    [w * 0.32, h + 0.382, d * 0.28],
    roofSnow,
    false,
  );
  for (let i = 0; i < Math.max(2, Math.floor(w / 0.8)); i += 1) {
    const xx =
      -w / 2 + 0.5 + i * ((w - 1) / (Math.max(2, Math.floor(w / 0.8)) - 1));
    box(group, [0.42, 0.34, 0.046], [xx, 0.72, d / 2 + 0.027], lit, false);
    box(group, [0.45, 0.043, 0.07], [xx, 0.93, d / 2 + 0.05], accent, false);
  }
  for (let i = 0; i < 2; i += 1) {
    box(
      group,
      [0.046, 0.29, 0.4],
      [w / 2 + 0.025, 0.76, -d / 4 + (i * d) / 2],
      lit,
      false,
    );
  }
  for (let i = 0; i < 4; i += 1) {
    box(
      group,
      [0.055, h * 0.73, 0.1],
      [-w / 2 + 0.18 + (i * (w - 0.36)) / 3, h * 0.51, -d / 2 - 0.03],
      accent,
      false,
    );
  }
  box(group, [0.55, 0.88, 0.075], [0, 0.59, d / 2 + 0.05], dark, false);
  box(group, [0.12, 0.06, 0.08], [0.15, 0.68, d / 2 + 0.1], lit, false);
  for (let i = 0; i < 3; i += 1) {
    box(
      group,
      [w / 4.2, 0.07, d / 4.4],
      [-w / 3 + (i * w) / 3, h + 0.405, -d * 0.17],
      dark,
    );
  }
  const label = makeLabel(title, detail);
  label.position.set(x, GROUND_Y + h + 1.17, z - d * 0.06);
  parent.add(label);
  const lamp = new THREE.PointLight(0xffc27b, 0.75, 4.4, 2);
  lamp.position.set(x, GROUND_Y + 1.02, z + d / 2 + 0.35);
  parent.add(lamp);
  return group;
}

const OUTPOST_POSITIONS = Object.freeze({
  region_west: [-6.7, -3.1],
  region_east: [6.75, -2.55],
  region_coastal: [-6.1, 3.4],
  mining_farm: [5.8, 3.95],
  harbor_press: [-0.95, -4.18],
  meridian_booking: [-2.48, -3.74],
  cedar_dispatch: [-3.62, 3.82],
  juniper_retail: [1.08, 4.25],
  northstar_projects: [5.05, -4.0],
});

function makeOutpost(parent, id, site) {
  const position = OUTPOST_POSITIONS[id];
  if (!position) return null;
  const group = new THREE.Group();
  group.position.set(position[0], GROUND_Y, position[1]);
  parent.add(group);
  const slate = material(0x405a5e, { metalness: 0.38, roughness: 0.58 });
  const teal = material(0x6b8c8a, { metalness: 0.27, roughness: 0.6 });
  const pale = material(0xd4e3dc, { metalness: 0.15, roughness: 0.54 });
  const warm = material(0xffc481, {
    emissive: 0xe99b55,
    emissiveIntensity: 1.6,
  });
  const blue = material(0x7de1e9, {
    emissive: 0x2ba5bd,
    emissiveIntensity: 1.3,
  });
  const violet = material(0x9f92be, { metalness: 0.26, roughness: 0.48 });
  box(group, [1.6, 0.11, 1.4], [0, 0.055, 0], material(0x839996), false);
  if (id.startsWith("region_")) {
    const roofHeight = id === "region_coastal" ? 0.97 : 0.82;
    box(group, [1.18, roofHeight, 0.98], [0, roofHeight / 2 + 0.11, 0], slate);
    box(group, [1.32, 0.12, 1.1], [0, roofHeight + 0.16, 0], pale);
    for (let i = -1; i <= 1; i += 1) {
      box(group, [0.18, 0.27, 0.04], [i * 0.31, 0.57, 0.51], blue, false);
    }
    cylinder(group, 0.17, 0.17, 0.16, [0.34, roofHeight + 0.3, -0.15], teal);
    cylinder(group, 0.06, 0.06, 0.31, [-0.36, roofHeight + 0.37, -0.23], pale);
  } else if (id === "mining_farm") {
    for (let i = -1; i <= 1; i += 1) {
      box(group, [0.37, 0.6, 1.04], [i * 0.43, 0.42, 0], slate);
      box(group, [0.26, 0.28, 0.05], [i * 0.43, 0.5, 0.55], warm, false);
    }
    cylinder(group, 0.13, 0.13, 0.87, [0.5, 0.58, -0.31], pale);
  } else if (id === "harbor_press") {
    box(group, [1.26, 0.83, 1.03], [0, 0.52, 0], teal);
    box(group, [1.42, 0.1, 1.15], [0, 1.02, 0], slate);
    for (let i = -1; i <= 1; i += 1) {
      box(group, [0.13, 0.33, 0.055], [i * 0.34, 0.57, 0.55], warm, false);
    }
    cylinder(group, 0.11, 0.11, 0.66, [-0.45, 1.36, -0.35], slate);
  } else if (id === "meridian_booking") {
    box(group, [1.2, 0.75, 0.96], [0, 0.49, 0], pale);
    const roof = new THREE.Mesh(new THREE.ConeGeometry(0.95, 0.58, 4), violet);
    roof.position.y = 1.13;
    roof.rotation.y = Math.PI / 4;
    roof.castShadow = true;
    group.add(roof);
    for (const x of [-0.33, 0.33])
      box(group, [0.24, 0.28, 0.045], [x, 0.55, 0.51], warm, false);
  } else if (id === "cedar_dispatch") {
    box(group, [1.38, 0.74, 1.02], [0, 0.46, 0], slate);
    box(group, [1.5, 0.09, 1.15], [0, 0.87, 0], teal);
    box(group, [0.62, 0.48, 0.05], [0.23, 0.39, 0.54], pale, false);
    box(group, [0.23, 0.22, 0.2], [-0.55, 0.22, 0.91], material(0x9a7562));
  } else if (id === "juniper_retail") {
    box(group, [1.19, 0.72, 0.98], [0, 0.47, 0], pale);
    box(group, [1.36, 0.11, 1.12], [0, 0.89, 0], teal);
    box(group, [1.26, 0.12, 0.48], [0, 0.78, 0.71], material(0xa4c5ae));
    box(group, [0.9, 0.35, 0.045], [0, 0.49, 0.51], warm, false);
  } else if (id === "northstar_projects") {
    box(group, [1.0, 1.02, 0.93], [0, 0.62, 0], slate);
    box(group, [0.68, 0.55, 0.7], [0, 1.4, 0], teal);
    box(group, [1.15, 0.1, 1.08], [0, 1.17, 0], pale);
    for (const y of [0.46, 0.82, 1.46]) {
      box(group, [0.44, 0.16, 0.05], [0, y, 0.49], blue, false);
    }
  }
  const label = makeLabel(site.name.toUpperCase(), site.category.toUpperCase());
  label.position.set(position[0], GROUND_Y + 2.15, position[1]);
  label.scale.set(2.3, 0.65, 1);
  label.visible = false;
  parent.add(label);
  return {
    group,
    label,
    position: new THREE.Vector3(position[0], GROUND_Y, position[1]),
  };
}

function makeAgents(parent) {
  const root = new THREE.Group();
  root.position.set(
    ROAD_GRAPH.vertices.depot.x,
    GROUND_Y + 0.055,
    ROAD_GRAPH.vertices.depot.z,
  );
  parent.add(root);
  const models = {};
  const animations = {};
  const tire = material(0x293d45, { roughness: 0.95 });
  const cyan = material(0x7be7ed, {
    emissive: 0x38bfd0,
    emissiveIntensity: 1.6,
    roughness: 0.3,
  });
  const amber = material(0xffc27a, {
    emissive: 0xe99f54,
    emissiveIntensity: 2.0,
  });
  const dark = material(0x30474d, { metalness: 0.39, roughness: 0.55 });

  // Terra: amber four-legged field rover, with paired cyan optical sensors.
  const terra = new THREE.Group();
  root.add(terra);
  const terraGold = material(0xe5a850, { metalness: 0.38, roughness: 0.45 });
  box(terra, [1.15, 0.38, 0.73], [0, 0.74, 0], terraGold);
  box(terra, [0.74, 0.16, 0.57], [0, 0.98, -0.06], dark);
  box(terra, [0.58, 0.3, 0.36], [0, 0.98, 0.48], terraGold);
  const terraLegs = [];
  for (const x of [-0.49, 0.49]) {
    for (const z of [-0.29, 0.31]) {
      const pivot = new THREE.Group();
      pivot.position.set(x, 0.73, z);
      terra.add(pivot);
      beam(
        pivot,
        [0, 0, 0],
        [x > 0 ? 0.12 : -0.12, -0.33, 0.04],
        0.085,
        terraGold,
      );
      beam(
        pivot,
        [x > 0 ? 0.12 : -0.12, -0.33, 0.04],
        [x > 0 ? 0.12 : -0.12, -0.64, 0.13],
        0.065,
        dark,
      );
      box(pivot, [0.24, 0.09, 0.29], [x > 0 ? 0.12 : -0.12, -0.66, 0.19], tire);
      terraLegs.push({
        pivot,
        offset: (x > 0 ? 0 : Math.PI) + (z > 0 ? 0 : Math.PI),
      });
    }
  }
  for (const x of [-0.2, 0.2]) {
    const optic = new THREE.Mesh(new THREE.SphereGeometry(0.1, 12, 8), cyan);
    optic.position.set(x, 1.02, 0.69);
    terra.add(optic);
  }
  const terraLamp = new THREE.Mesh(
    new THREE.SphereGeometry(0.11, 12, 8),
    amber,
  );
  terraLamp.position.set(0, 1.22, 0.36);
  terra.add(terraLamp);
  const terraLight = new THREE.PointLight(0xffb76d, 1.2, 3.5, 2);
  terraLight.position.copy(terraLamp.position);
  terra.add(terraLight);
  models.terra = terra;
  animations.terra = { legs: terraLegs, headHeight: 1.35, light: terraLight };

  // DeepSeek: low, blue tracked survey crawler with a scanning mast.
  const deepseek = new THREE.Group();
  root.add(deepseek);
  const navy = material(0x2d4f70, { metalness: 0.49, roughness: 0.44 });
  const blueLight = material(0x8dc6f1, {
    emissive: 0x4b8bc9,
    emissiveIntensity: 1.6,
  });
  box(deepseek, [1.3, 0.28, 0.83], [0, 0.42, 0], navy);
  box(deepseek, [0.86, 0.32, 0.64], [0, 0.67, 0.02], dark);
  for (const x of [-0.57, 0.57]) {
    box(deepseek, [0.24, 0.32, 1.08], [x, 0.24, 0], tire);
    for (const z of [-0.37, 0.37]) {
      const roller = cylinder(
        deepseek,
        0.16,
        0.16,
        0.26,
        [x, 0.23, z],
        navy,
        12,
      );
      roller.rotation.z = Math.PI / 2;
    }
  }
  cylinder(deepseek, 0.055, 0.055, 0.57, [0, 1.08, 0], navy);
  const scanner = new THREE.Mesh(
    new THREE.SphereGeometry(0.19, 12, 8),
    blueLight,
  );
  scanner.position.set(0, 1.38, 0.1);
  deepseek.add(scanner);
  box(deepseek, [0.38, 0.08, 0.05], [0, 0.65, 0.45], blueLight, false);
  models.deepseek = deepseek;
  animations.deepseek = { legs: [], headHeight: 1.62, scanner };

  // Qwen: ivory biped with a violet lens hood and distinct upright profile.
  const qwen = new THREE.Group();
  root.add(qwen);
  const ivory = material(0xe7e8d9, { metalness: 0.22, roughness: 0.48 });
  const violet = material(0x887ab6, { metalness: 0.34, roughness: 0.48 });
  const violetLight = material(0xbb9cf2, {
    emissive: 0x8361c0,
    emissiveIntensity: 1.5,
  });
  const qwenLegs = [];
  for (const x of [-0.27, 0.27]) {
    const pivot = new THREE.Group();
    pivot.position.set(x, 0.79, 0);
    qwen.add(pivot);
    beam(pivot, [0, 0, 0], [0, -0.38, 0.06], 0.12, ivory);
    beam(pivot, [0, -0.38, 0.06], [0, -0.69, 0.15], 0.09, violet);
    box(pivot, [0.3, 0.1, 0.36], [0, -0.71, 0.25], ivory);
    qwenLegs.push({ pivot, offset: x < 0 ? 0 : Math.PI });
  }
  box(qwen, [0.72, 0.78, 0.51], [0, 1.17, 0], ivory);
  box(qwen, [0.79, 0.18, 0.53], [0, 1.55, 0], violet);
  for (const x of [-0.46, 0.46]) {
    beam(qwen, [x * 0.72, 1.39, 0], [x, 0.91, 0.1], 0.075, ivory);
  }
  const qwenHead = new THREE.Mesh(
    new THREE.SphereGeometry(0.33, 16, 10),
    ivory,
  );
  qwenHead.position.y = 1.88;
  qwen.add(qwenHead);
  box(qwen, [0.51, 0.18, 0.06], [0, 1.89, 0.3], violetLight, false);
  models.qwen = qwen;
  animations.qwen = { legs: qwenLegs, headHeight: 2.18 };

  // SP-Lense: wide teal hexapod, ring optics and six articulated outriggers.
  const sp = new THREE.Group();
  root.add(sp);
  const teal = material(0x3f8a8b, { metalness: 0.44, roughness: 0.46 });
  const deepTeal = material(0x2b5d66, { metalness: 0.45, roughness: 0.45 });
  const spLegs = [];
  const shell = new THREE.Mesh(new THREE.SphereGeometry(1, 16, 10), teal);
  shell.scale.set(0.72, 0.3, 0.53);
  shell.position.y = 0.72;
  shell.castShadow = true;
  sp.add(shell);
  box(sp, [0.83, 0.1, 0.43], [0, 0.97, 0], deepTeal);
  for (const x of [-1, 1]) {
    for (const z of [-0.43, 0, 0.43]) {
      const pivot = new THREE.Group();
      pivot.position.set(x * 0.58, 0.7, z);
      sp.add(pivot);
      beam(pivot, [0, 0, 0], [x * 0.31, -0.23, 0], 0.065, deepTeal);
      beam(pivot, [x * 0.31, -0.23, 0], [x * 0.42, -0.62, 0.09], 0.047, teal);
      box(pivot, [0.13, 0.08, 0.19], [x * 0.42, -0.64, 0.11], dark);
      spLegs.push({ pivot, offset: (x < 0 ? Math.PI : 0) + (z + 0.43) * 3 });
    }
  }
  const eye = new THREE.Mesh(new THREE.TorusGeometry(0.24, 0.07, 8, 24), cyan);
  eye.position.set(0, 0.86, 0.52);
  sp.add(eye);
  const opticCore = new THREE.Mesh(new THREE.SphereGeometry(0.11, 12, 8), cyan);
  opticCore.position.set(0, 0.86, 0.55);
  sp.add(opticCore);
  cylinder(sp, 0.04, 0.04, 0.45, [0, 1.3, -0.21], deepTeal);
  const topEye = new THREE.Mesh(new THREE.SphereGeometry(0.12, 12, 8), amber);
  topEye.position.set(0, 1.57, -0.21);
  sp.add(topEye);
  models.sp_lense = sp;
  animations.sp_lense = { legs: spLegs, headHeight: 1.72 };

  for (const [id, group] of Object.entries(models))
    group.visible = id === "terra";
  return { root, models, animations, active: "terra" };
}

export function createScene(
  canvas,
  { onReady, onError, onArrive, manual = false } = {},
) {
  let renderer;
  try {
    if (!(canvas instanceof HTMLCanvasElement)) {
      throw new TypeError("createScene requires a canvas element");
    }
    // Probe on a separate canvas so a missing GL context does not claim the
    // visible canvas before the Canvas2D fallback can use it.
    const probe = document.createElement("canvas");
    const probeContext =
      probe.getContext("webgl2") || probe.getContext("webgl");
    const glAvailable = Boolean(probeContext);
    probeContext?.getExtension("WEBGL_lose_context")?.loseContext();
    if (glAvailable) {
      try {
        renderer = new THREE.WebGLRenderer({
          canvas,
          antialias: true,
          alpha: false,
          powerPreference: "high-performance",
        });
      } catch {
        renderer = createSoftwareRenderer(canvas);
      }
    } else {
      renderer = createSoftwareRenderer(canvas);
    }
  } catch (error) {
    onError?.(error);
    return {
      setEvent() {},
      setView() {},
      zoomBy() {},
      resetView() {},
      focusSite() {},
      setPaused() {},
      stepTravel() {},
      resetTravel() {},
      getAgentScreenPosition() {
        return { x: 0, y: 0, visible: false };
      },
      renderNow() {},
      renderFrame() {},
      dispose() {},
    };
  }

  if (renderer instanceof THREE.WebGLRenderer) {
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.22;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  }

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xe3ebe7);
  scene.fog = new THREE.Fog(0xe3ebe7, 29, 65);
  const camera = new THREE.PerspectiveCamera(37, 850 / 470, 0.1, 160);
  camera.position.copy(INITIAL_CAMERA);
  camera.lookAt(INITIAL_TARGET);
  const controls = new OrbitControls(camera, canvas);
  controls.target.copy(INITIAL_TARGET);
  controls.enableDamping = true;
  controls.dampingFactor = 0.075;
  controls.enablePan = true;
  controls.minDistance = 8;
  controls.maxDistance = 56;
  controls.minPolarAngle = 0.16;
  controls.maxPolarAngle = Math.PI * 0.49;
  controls.keyPanSpeed = 18;
  if (canvas.tabIndex < 0) canvas.tabIndex = 0;
  canvas.setAttribute(
    "aria-label",
    canvas.getAttribute("aria-label") ||
      "Interactive Arctic relay station diorama. Drag to orbit, scroll to zoom, arrow keys to pan.",
  );
  controls.listenToKeyEvents(canvas);
  const focusCanvas = () => canvas.focus({ preventScroll: true });
  canvas.addEventListener("pointerdown", focusCanvas);

  const hemi = new THREE.HemisphereLight(0xf7fff5, 0x455a60, 1.55);
  scene.add(hemi);
  const sun = new THREE.DirectionalLight(0xfff2da, 2.5);
  sun.position.set(-10, 19, 15);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.camera.left = -20;
  sun.shadow.camera.right = 20;
  sun.shadow.camera.top = 18;
  sun.shadow.camera.bottom = -18;
  sun.shadow.camera.near = 1;
  sun.shadow.camera.far = 55;
  sun.shadow.bias = -0.00028;
  sun.shadow.normalBias = 0.025;
  sun.shadow.radius = 3;
  scene.add(sun);
  const skylight = new THREE.DirectionalLight(0xc5dee4, 0.68);
  skylight.position.set(8, 11, -12);
  scene.add(skylight);

  const world = new THREE.Group();
  scene.add(world);
  makeIsland(world);
  addCoast(world);

  const roads = new THREE.Group();
  world.add(roads);
  const roadTone = 0x3c5056;
  const shoulderTone = 0xe5eee5;
  const dashTone = material(0xe7d7aa, { roughness: 1 });
  for (const [a, b] of ROAD_GRAPH.edges) {
    const from = ROAD_GRAPH.vertices[a];
    const to = ROAD_GRAPH.vertices[b];
    const width = a === "hub" || b === "hub" ? 0.72 : 0.62;
    ribbon(
      roads,
      [
        [from.x, from.z],
        [to.x, to.z],
      ],
      width + 0.2,
      shoulderTone,
      0.038,
    );
    ribbon(
      roads,
      [
        [from.x, from.z],
        [to.x, to.z],
      ],
      width,
      roadTone,
      0.063,
    );
    const dx = to.x - from.x;
    const dz = to.z - from.z;
    const length = Math.hypot(dx, dz);
    const count = Math.floor(length / 0.86);
    const angle = Math.atan2(dx, dz);
    for (let i = 0; i < count; i += 1) {
      const t = (i + 0.5) / count;
      const dash = box(
        roads,
        [0.045, 0.014, 0.28],
        [from.x + dx * t, GROUND_Y + 0.08, from.z + dz * t],
        dashTone,
        false,
      );
      dash.rotation.y = angle;
    }
  }
  const junctionMaterial = material(0x3c5056, { roughness: 1 });
  const junctionSnow = material(0xe5eee5, { roughness: 1 });
  for (const [name, point] of Object.entries(ROAD_GRAPH.vertices)) {
    const junction = name === "hub" ? 0.72 : 0.31;
    cylinder(
      roads,
      junction + 0.09,
      junction + 0.09,
      0.027,
      [point.x, GROUND_Y + 0.044, point.z],
      junctionSnow,
      22,
    );
    cylinder(
      roads,
      junction,
      junction,
      0.031,
      [point.x, GROUND_Y + 0.075, point.z],
      junctionMaterial,
      22,
    );
  }
  const roadMark = material(0xd4e6dc, { roughness: 1 });
  for (const [x, z] of [
    [-2.7, 0.34],
    [0.6, -0.18],
    [1.38, 1.74],
  ]) {
    box(roads, [0.19, 0.018, 0.045], [x, GROUND_Y + 0.082, z], roadMark, false);
  }

  const relay = makeBuilding(world, {
    x: -4.62,
    z: -1.82,
    w: 2.9,
    d: 2.17,
    h: 1.54,
    title: "RELAY / 01",
    detail: "Signals + continuity",
    tone: 0x52777a,
  });
  const compute = makeBuilding(world, {
    x: 3.46,
    z: -2.42,
    w: 3.65,
    d: 2.25,
    h: 1.83,
    title: "COMPUTE / 02",
    detail: "Core + replicas",
    tone: 0x486b70,
  });
  const power = makeBuilding(world, {
    x: 4.05,
    z: 1.55,
    w: 2.74,
    d: 2.05,
    h: 1.33,
    title: "POWER / 03",
    detail: "Grid + reserves",
    tone: 0x648383,
  });
  const dish = makeTower(world);

  const equipment = material(0x678487, { metalness: 0.48, roughness: 0.51 });
  const darkEquipment = material(0x385257, {
    metalness: 0.37,
    roughness: 0.55,
  });
  for (let i = 0; i < 3; i += 1) {
    const x = 5.82 + i * 0.5;
    cylinder(
      world,
      0.27,
      0.27,
      0.94,
      [x, GROUND_Y + 0.51, 1.2 + (i % 2) * 0.77],
      equipment,
      14,
    );
    cylinder(
      world,
      0.3,
      0.3,
      0.06,
      [x, GROUND_Y + 1.0, 1.2 + (i % 2) * 0.77],
      darkEquipment,
      14,
    );
  }
  for (let i = 0; i < 3; i += 1) {
    const vent = box(
      compute,
      [0.43, 0.28, 0.6],
      [-1.1 + i * 1.07, 2.19, -0.1],
      equipment,
    );
    vent.rotation.y = 0.08;
  }
  box(relay, [0.54, 0.11, 0.44], [0.84, 1.9, -0.39], darkEquipment);
  box(power, [0.75, 0.23, 0.53], [-0.72, 1.74, -0.3], equipment);

  const outposts = {};
  for (const [id, site] of Object.entries(SITES)) {
    if (OUTPOST_POSITIONS[id]) outposts[id] = makeOutpost(world, id, site);
  }
  const siteCenters = {
    operations: new THREE.Vector3(-4.62, GROUND_Y, -1.82),
    region_north: new THREE.Vector3(3.46, GROUND_Y, -2.42),
    market: new THREE.Vector3(4.05, GROUND_Y, 1.55),
  };
  for (const [id, outpost] of Object.entries(outposts))
    siteCenters[id] = outpost.position;

  const pineLocations = [
    [-7.85, 0.52, 0.86],
    [-6.85, -4.35, 0.73],
    [-4.5, -4.8, 0.96],
    [2.65, -4.71, 0.82],
    [7.38, 0.32, 0.87],
    [4.13, 4.76, 0.71],
    [-1.54, 4.72, 0.76],
    [-5.2, 4.38, 0.82],
    [-7.28, 2.12, 0.68],
  ];
  pineLocations.forEach(([x, z, scale]) => makePine(world, x, z, scale));

  const markerRings = {};
  const markerLights = {};
  for (const name of Object.keys(SITES)) {
    const vertexId = ROAD_GRAPH.stations[name];
    const point = ROAD_GRAPH.vertices[vertexId];
    const base = new THREE.Mesh(
      new THREE.RingGeometry(0.25, 0.34, 28),
      new THREE.MeshBasicMaterial({
        color: 0xffc079,
        transparent: true,
        opacity: 0.45,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    );
    base.rotation.x = -Math.PI / 2;
    base.position.set(point.x, GROUND_Y + 0.097, point.z);
    world.add(base);
    markerRings[name] = base;
    const light = new THREE.PointLight(0xffbd71, 0.15, 2.2, 2);
    light.position.set(point.x, GROUND_Y + 0.62, point.z);
    world.add(light);
    markerLights[name] = light;
  }

  const traveler = new RoadTraveler(ROAD_GRAPH, { startStation: "depot" });
  const agents = makeAgents(world);
  let activeStation = null;
  let trip = null;
  let focusedSite = null;
  let view = "orbit";
  let followDistance = 1;
  let disposed = false;
  let frame = 0;
  let lastTime = performance.now();
  let sceneTime = 0;
  let gaitTime = 0;
  let reportedError = false;

  function resize() {
    if (disposed) return;
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(
      1,
      Math.round(rect.width || canvas.clientWidth || 850),
    );
    const height = Math.max(
      1,
      Math.round(rect.height || canvas.clientHeight || 470),
    );
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.8));
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  }
  const observer =
    typeof ResizeObserver !== "undefined" ? new ResizeObserver(resize) : null;
  observer?.observe(canvas);
  window.addEventListener("resize", resize);
  resize();

  function selectModel(value) {
    if (value == null) return;
    const name = String(value).toLowerCase();
    let key = null;
    if (name.includes("sp-lense") || name.includes("sp_lense") || name === "sp")
      key = "sp_lense";
    else if (name.includes("deepseek")) key = "deepseek";
    else if (name.includes("terra")) key = "terra";
    else if (name.includes("qwen") || name.includes("base")) key = "qwen";
    if (!key || key === agents.active) return;
    for (const [id, group] of Object.entries(agents.models))
      group.visible = id === key;
    agents.active = key;
  }

  function syncAgent(state) {
    agents.root.position.set(
      state.position.x,
      GROUND_Y + 0.055,
      state.position.z,
    );
    if (state.moving) agents.root.rotation.y = state.heading;
  }

  function routeLength(state) {
    let previous = state.position;
    let total = 0;
    for (const vertexId of state.waypoints) {
      const next = ROAD_GRAPH.vertices[vertexId];
      total += Math.hypot(next.x - previous.x, next.z - previous.z);
      previous = next;
    }
    return total;
  }

  function setEvent(event) {
    if (disposed || !event || typeof event !== "object") return false;
    selectModel(event.model);
    const requested = event.station ?? event.site;
    if (requested == null || requested === "") return true;
    const station = canonicalSite(String(requested).toLowerCase());
    if (!SITES[station]) {
      onError?.(new RangeError(`Unknown Game site: ${requested}`));
      return false;
    }
    activeStation = station;
    try {
      const state = traveler.retarget(station);
      const distance = routeLength(state);
      if (distance < 1e-6) {
        trip = null;
        onArrive?.({ station, model: agents.active });
        return true;
      }
      const eventMs =
        Number.isFinite(event.travelMs) && event.travelMs > 0
          ? event.travelMs
          : 2700;
      const moveSeconds = THREE.MathUtils.clamp(
        (eventMs / 1000) * (2 / 3),
        0.25,
        12,
      );
      trip = { station, speed: distance / moveSeconds };
      return true;
    } catch (error) {
      onError?.(error);
      return false;
    }
  }

  function setPaused(paused) {
    if (disposed) return;
    if (paused) traveler.pause();
    else traveler.resume();
  }

  function stepTravel(distance = 1) {
    if (disposed) return null;
    try {
      const state = traveler.step(distance);
      syncAgent(state);
      if (trip && state.arrived) {
        const station = trip.station;
        trip = null;
        onArrive?.({ station, model: agents.active });
      }
      renderNow();
      return state;
    } catch (error) {
      onError?.(error);
      return null;
    }
  }

  function resetTravel() {
    if (disposed) return;
    trip = null;
    activeStation = null;
    const state = traveler.reset("depot");
    syncAgent(state);
    agents.root.rotation.y = 0;
    renderNow();
  }

  function setView(next) {
    if (disposed || !["orbit", "top", "follow"].includes(next)) return;
    view = next;
    if (next === "follow") {
      controls.enabled = false;
      camera.up.set(0, 1, 0);
      const site = siteCenters[activeStation] || INITIAL_TARGET;
      const target = agents.root.position.clone().lerp(site, 0.34);
      target.y = 0.85;
      const position = target
        .clone()
        .add(new THREE.Vector3(10.7, 8.1, 13.3).multiplyScalar(followDistance));
      camera.position.copy(position);
      camera.lookAt(target);
    } else {
      controls.enabled = true;
      controls.enableRotate = next === "orbit";
      controls.enablePan = next === "orbit";
      if (next === "top") {
        camera.up.set(0, 0, -1);
        controls.target.set(0, 0, 0);
        camera.position.set(0, 27, 0.01);
      } else {
        camera.up.set(0, 1, 0);
        controls.target.copy(INITIAL_TARGET);
        camera.position.copy(INITIAL_CAMERA);
      }
      camera.lookAt(controls.target);
      controls.update();
    }
  }

  function focusSite(id) {
    if (disposed) return false;
    const site = canonicalSite(String(id || "").toLowerCase());
    const center = siteCenters[site];
    if (!center) return false;
    if (focusedSite && outposts[focusedSite])
      outposts[focusedSite].label.visible = false;
    focusedSite = site;
    if (outposts[site]) outposts[site].label.visible = true;
    view = "orbit";
    controls.enabled = true;
    controls.enableRotate = true;
    controls.enablePan = true;
    camera.up.set(0, 1, 0);
    controls.target.copy(center).add(new THREE.Vector3(0, 0.84, 0));
    camera.position.copy(controls.target).add(new THREE.Vector3(5.5, 4.9, 7.2));
    camera.lookAt(controls.target);
    controls.update();
    return true;
  }

  function zoomBy(factor) {
    if (disposed || !Number.isFinite(factor) || factor <= 0) return;
    if (view === "follow") {
      followDistance = THREE.MathUtils.clamp(
        followDistance / factor,
        0.55,
        2.2,
      );
      return;
    }
    const offset = camera.position.clone().sub(controls.target);
    const distance = THREE.MathUtils.clamp(
      offset.length() / factor,
      controls.minDistance,
      controls.maxDistance,
    );
    camera.position.copy(controls.target).add(offset.setLength(distance));
    controls.update();
  }

  function resetView() {
    if (disposed) return;
    followDistance = 1;
    if (focusedSite && outposts[focusedSite])
      outposts[focusedSite].label.visible = false;
    focusedSite = null;
    setView("orbit");
  }

  function updateAndRender(dt) {
    if (disposed) return;
    try {
      dt = THREE.MathUtils.clamp(Number.isFinite(dt) ? dt : 0, 0, 0.25);
      sceneTime += dt;
      dish.rotation.y = 0.42 + Math.sin(sceneTime * 0.34) * 0.1;
      const animation = agents.animations[agents.active];
      if (agents.active === "terra")
        animation.light.intensity = 1.1 + Math.sin(sceneTime * 3.7) * 0.24;
      if (agents.active === "deepseek")
        animation.scanner.rotation.y = sceneTime * 0.85;
      for (const [name, ring] of Object.entries(markerRings)) {
        const selected = name === activeStation;
        const pulse = 0.5 + 0.5 * Math.sin(sceneTime * 4.2);
        ring.material.opacity = selected ? 0.55 + pulse * 0.34 : 0.2;
        ring.scale.setScalar(selected ? 1 + pulse * 0.2 : 1);
        markerLights[name].intensity = selected ? 0.95 + pulse * 0.42 : 0.13;
      }
      let moving = false;
      if (trip && !traveler.getState().paused) {
        const state = traveler.advance(trip.speed * dt);
        syncAgent(state);
        moving = state.moving;
        if (state.arrived) {
          const station = trip.station;
          trip = null;
          onArrive?.({ station, model: agents.active });
        }
      }
      if (moving) gaitTime += dt;
      const gaitAmplitude = moving
        ? agents.active === "qwen"
          ? 0.28
          : 0.19
        : 0.025;
      animation.legs.forEach(({ pivot, offset }) => {
        pivot.rotation.x = Math.sin(gaitTime * 10.5 + offset) * gaitAmplitude;
      });
      agents.root.position.y =
        GROUND_Y + 0.055 + (moving ? Math.sin(gaitTime * 21) * 0.012 : 0);
      if (view === "follow") {
        const site = siteCenters[activeStation] || INITIAL_TARGET;
        const target = agents.root.position.clone().lerp(site, 0.34);
        target.y = 0.85;
        const desired = target
          .clone()
          .add(
            new THREE.Vector3(10.7, 8.1, 13.3).multiplyScalar(followDistance),
          );
        camera.position.lerp(desired, Math.min(1, dt * 3.2));
        camera.lookAt(target);
      } else {
        controls.update();
      }
      renderer.render(scene, camera);
    } catch (error) {
      if (!reportedError) {
        reportedError = true;
        onError?.(error);
      }
    }
  }

  function tick(now) {
    if (disposed) return;
    frame = requestAnimationFrame(tick);
    const dt = Math.min(0.06, Math.max(0, (now - lastTime) / 1000));
    lastTime = now;
    updateAndRender(dt);
  }

  function renderNow() {
    if (disposed) return;
    try {
      if (view !== "follow") controls.update();
      renderer.render(scene, camera);
    } catch (error) {
      if (!reportedError) {
        reportedError = true;
        onError?.(error);
      }
    }
  }

  function renderFrame(deltaSeconds) {
    if (!manual) {
      renderNow();
      return;
    }
    updateAndRender(deltaSeconds);
  }

  function getAgentScreenPosition() {
    if (disposed) return { x: 0, y: 0, visible: false };
    camera.updateMatrixWorld();
    agents.root.updateWorldMatrix(true, false);
    const headHeight = agents.animations[agents.active].headHeight;
    const point = agents.root.localToWorld(
      new THREE.Vector3(0, headHeight + 0.23, 0),
    );
    point.project(camera);
    const rect = canvas.getBoundingClientRect();
    return {
      x: (point.x + 1) * rect.width * 0.5,
      y: (1 - point.y) * rect.height * 0.5,
      visible:
        point.z >= -1 &&
        point.z <= 1 &&
        Math.abs(point.x) <= 1 &&
        Math.abs(point.y) <= 1,
    };
  }

  function dispose() {
    if (disposed) return;
    disposed = true;
    cancelAnimationFrame(frame);
    observer?.disconnect();
    window.removeEventListener("resize", resize);
    canvas.removeEventListener("pointerdown", focusCanvas);
    controls.dispose();
    const geometries = new Set();
    const materials = new Set();
    const textures = new Set();
    scene.traverse((object) => {
      if (object.geometry) geometries.add(object.geometry);
      if (object.material) {
        for (const mat of Array.isArray(object.material)
          ? object.material
          : [object.material]) {
          materials.add(mat);
          if (mat.map) textures.add(mat.map);
        }
      }
    });
    geometries.forEach((geometry) => geometry.dispose());
    materials.forEach((mat) => mat.dispose());
    textures.forEach((texture) => texture.dispose());
    renderer.dispose();
  }

  try {
    renderer.render(scene, camera);
    onReady?.();
  } catch (error) {
    if (!reportedError) onError?.(error);
    reportedError = true;
  }
  if (!manual) frame = requestAnimationFrame(tick);
  return {
    setEvent,
    setView,
    focusSite,
    setPaused,
    stepTravel,
    resetTravel,
    zoomBy,
    resetView,
    getAgentScreenPosition,
    renderNow,
    renderFrame,
    dispose,
  };
}
