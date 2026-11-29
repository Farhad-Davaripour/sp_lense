import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoadTraveler } from "./roads.js";
import { SITES, canonicalSite } from "./world.js";
import { createSoftwareRenderer } from "./software-view.js";
import { ROAD_GRAPH } from "./road-layout.js";
import { addCoast } from "./coast.js";
import { createBuildingKit } from "./building-kit.js";
import { buildLandmark, SITE_POSITIONS } from "./buildings.js";
import { makeIsland, islandSurfaceY } from "./island.js?rev=landmarks";
export { ROAD_GRAPH } from "./road-layout.js";

// The scene is deliberately self-contained: geometry, labels and lighting are
// generated locally, and the surface scans are bundled with the viewer.
const TAU = Math.PI * 2;
const GROUND_Y = 0.52;
const INITIAL_CAMERA = new THREE.Vector3(11.9, 10.4, 16.4);
const INITIAL_TARGET = new THREE.Vector3(0.5, 0.1, 0.25);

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

function makePine(parent, x, z, scale = 1) {
  // One merged, faceted mesh per tree: an exposed leaning trunk and uneven
  // swept boughs. Snow is a thin top surface, never a second cone shell.
  const seed =
    (Math.round((x + 32) * 1193) ^ Math.round((z + 32) * 3761)) >>> 0;
  const rng = randomFrom(seed);
  const group = new THREE.Group();
  group.position.set(x, islandSurfaceY(x, z) + 0.012, z);
  group.scale.set(
    scale * (0.92 + rng() * 0.16),
    scale * (0.91 + rng() * 0.23),
    scale,
  );
  group.rotation.y = (rng() - 0.5) * 0.35;
  parent.add(group);
  const height = 1.68 + rng() * 0.28;
  const lean = 0.11 + rng() * 0.11;
  const positions = [];
  const colors = [];
  const forest = [0x244a49, 0x2f5b56, 0x37635b, 0x467167].map(
    (v) => new THREE.Color(v),
  );
  const underside = new THREE.Color(0x19383b);
  const snow = [new THREE.Color(0xd8e5df), new THREE.Color(0xedf4e9)];
  const bark = new THREE.Color(0x394d4d);
  const addFace = (a, b, c, tone) => {
    positions.push(...a, ...b, ...c);
    for (let i = 0; i < 3; i += 1) colors.push(tone.r, tone.g, tone.b);
  };
  const trunkAt = (y) => [lean * (y / height) ** 1.3, y, -0.045 * (y / height)];
  const radial = (origin, angle, distance, dy = 0) => [
    origin[0] + Math.cos(angle) * distance,
    origin[1] + dy,
    origin[2] + Math.sin(angle) * distance,
  ];

  // A tapered six-sided trunk stays visible through the open crown.
  const sides = 6;
  for (let tier = 0; tier < 2; tier += 1) {
    const lowY = tier ? height * 0.58 : 0;
    const highY = tier ? height : height * 0.58;
    const low = trunkAt(lowY);
    const high = trunkAt(highY);
    const lowRadius = tier ? 0.055 : 0.095;
    const highRadius = tier ? 0.018 : 0.055;
    for (let i = 0; i < sides; i += 1) {
      const a = (TAU * i) / sides;
      const b = (TAU * (i + 1)) / sides;
      const p0 = radial(low, a, lowRadius);
      const p1 = radial(low, b, lowRadius);
      const p2 = radial(high, a, highRadius);
      const p3 = radial(high, b, highRadius);
      addFace(p0, p1, p2, bark);
      addFace(p1, p3, p2, bark);
    }
  }

  const whorls = 7;
  const spin = rng() * TAU;
  for (let level = 0; level < whorls; level += 1) {
    const fraction = level / (whorls - 1);
    const y = 0.3 + fraction * (height - 0.44);
    const branches = level < 2 ? 7 : level < 5 ? 6 : 5;
    const baseReach =
      (0.65 * (1 - fraction) ** 0.84 + 0.14) * (0.9 + rng() * 0.18);
    const levelTurn = spin + level * 0.37;
    for (let i = 0; i < branches; i += 1) {
      const angle = levelTurn + (TAU * i) / branches + (rng() - 0.5) * 0.14;
      const windReach = 0.86 + Math.cos(angle) * 0.23;
      const reach = baseReach * windReach * (0.84 + rng() * 0.27);
      const drop = (0.15 + (1 - fraction) * 0.15) * (0.8 + rng() * 0.35);
      const root = trunkAt(y);
      const ridge = radial(root, angle, reach * 0.43, 0.11 - fraction * 0.03);
      const left = radial(root, angle - 0.25, reach * 0.76, -drop * 0.55);
      const right = radial(root, angle + 0.25, reach * 0.76, -drop * 0.55);
      const tip = radial(root, angle, reach, -drop);
      const lower = radial(root, angle, reach * 0.51, -0.14 - drop * 0.26);
      const green = forest[(level + i) % forest.length];
      addFace(root, left, ridge, green);
      addFace(root, ridge, right, green);
      addFace(ridge, left, tip, green);
      addFace(ridge, tip, right, green);
      addFace(root, lower, left, underside);
      addFace(root, right, lower, underside);
      addFace(lower, tip, left, underside);
      addFace(lower, right, tip, underside);
      if (level >= 2 && (i + level) % 3 !== 0) {
        const snowRoot = radial(
          root,
          angle,
          reach * 0.41,
          0.118 - fraction * 0.03,
        );
        const snowLeft = radial(
          root,
          angle - 0.17,
          reach * 0.7,
          -drop * 0.46 + 0.025,
        );
        const snowRight = radial(
          root,
          angle + 0.17,
          reach * 0.7,
          -drop * 0.46 + 0.025,
        );
        const snowTip = radial(root, angle, reach * 0.84, -drop * 0.73 + 0.025);
        const frost = snow[(i + level) % snow.length];
        addFace(snowRoot, snowLeft, snowTip, frost);
        addFace(snowRoot, snowTip, snowRight, frost);
      }
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute(
    "position",
    new THREE.Float32BufferAttribute(positions, 3),
  );
  geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  geometry.computeVertexNormals();
  const mesh = new THREE.Mesh(
    geometry,
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      side: THREE.DoubleSide,
      flatShading: true,
      roughness: 0.96,
    }),
  );
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  group.add(mesh);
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

  const dish = makeTower(world);
  const kit = createBuildingKit(),
    outposts = {},
    siteCenters = {};
  for (const [id, site] of Object.entries(SITES)) {
    const [x, z] = SITE_POSITIONS[id];
    const group = buildLandmark(id, kit);
    const bounds = new THREE.Box3().setFromObject(group);
    const base = islandSurfaceY(x, z) - 0.012;
    group.position.set(x, base, z);
    world.add(group);
    const label = makeLabel(
      site.name.toUpperCase(),
      site.category.toUpperCase(),
    );
    label.position.set(x, base + bounds.max.y + 0.46, z);
    label.scale.set(2.1, 0.59, 1);
    label.visible = false;
    world.add(label);
    outposts[id] = { group, label, bounds };
    siteCenters[id] = group.position.clone();
  }

  const pineLocations = [
    [-11.6, 2.4, 0.8],
    [-11.9, 1.45, 0.55],
    [-11.1, 2.0, 0.53],
    [-10.3, -3.9, 0.94],
    [-9.6, -4.45, 0.6],
    [8.6, -5.0, 0.85],
    [9.2, -4.65, 0.62],
    [9.0, -5.55, 0.45],
    [10.5, 2.5, 0.7],
    [10.05, 2.95, 0.44],
    [-6.7, 5.8, 0.52],
    [-7.3, 5.25, 0.63],
    [1.85, -7.2, 0.69],
    [2.48, -7.48, 0.47],
    [-7.85, 0.52, 0.86],
    [-7.25, 1.37, 0.46],
    [-8.9, -5.55, 0.73],
    [-5.95, -6.6, 0.96],
    [4.5, -6.71, 0.82],
    [7.38, 0.32, 0.87],
    [5.9, 6.95, 0.71],
    [-1.54, 4.72, 0.76],
    [-5.4, 6.8, 0.82],
    [-9.88, 3.72, 0.68],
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

  let previousWidthFit;
  function resize() {
    if (disposed) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;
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
    const widthFit = Math.max(1, 1.65 / camera.aspect);
    if (
      previousWidthFit &&
      view !== "follow" &&
      widthFit !== previousWidthFit
    ) {
      camera.position
        .sub(controls.target)
        .multiplyScalar(widthFit / previousWidthFit)
        .add(controls.target);
    }
    previousWidthFit = widthFit;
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

  function showDestination() {
    for (const [key, site] of Object.entries(outposts))
      site.label.visible = !focusedSite && key === activeStation;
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
    showDestination();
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
    showDestination();
    const state = traveler.reset("depot");
    syncAgent(state);
    agents.root.rotation.y = 0;
    renderNow();
  }

  const followTarget = new THREE.Vector3();
  function frameApproach() {
    const center = siteCenters[activeStation] ?? INITIAL_TARGET;
    const rover = agents.root.position;
    const target = rover.clone().lerp(center, 0.48);
    target.y = GROUND_Y + 0.7;
    const curb = ROAD_GRAPH.vertices[ROAD_GRAPH.stations[activeStation]];
    const facing = curb
      ? new THREE.Vector3(curb.x - center.x, 0, curb.z - center.z).normalize()
      : new THREE.Vector3(0.5, 0, 1).normalize();
    // Look slightly across the facade so its depth and side equipment stay visible.
    facing.applyAxisAngle(new THREE.Vector3(0, 1, 0), 0.94);
    const distance = 8.9 + Math.min(3.5, rover.distanceTo(center) * 0.3);
    const narrow = Math.max(1, 1.12 / camera.aspect);
    const offset = facing
      .multiplyScalar(distance)
      .add(new THREE.Vector3(0, distance * 0.58, 0))
      .multiplyScalar(followDistance * narrow);
    return { target, position: target.clone().add(offset) };
  }

  function setView(next) {
    if (disposed || !["orbit", "top", "follow"].includes(next)) return;
    view = next;
    controls.minDistance = 8;
    focusedSite = null;
    showDestination();
    if (next === "follow") {
      controls.enabled = false;
      camera.up.set(0, 1, 0);
      const frame = frameApproach();
      followTarget.copy(frame.target);
      camera.position.copy(frame.position);
      camera.lookAt(followTarget);
    } else {
      controls.enabled = true;
      controls.enableRotate = next === "orbit";
      controls.enablePan = next === "orbit";
      if (next === "top") {
        camera.up.set(0, 0, -1);
        controls.target.set(0, 0, 0);
        camera.position.set(
          0,
          Math.SQRT2 * Math.max(27, 39 / camera.aspect),
          0.01,
        );
      } else {
        camera.up.set(0, 1, 0);
        controls.target.copy(INITIAL_TARGET);
        const fit = 1.09 * Math.SQRT2 * Math.max(1, 1.65 / camera.aspect);
        camera.position
          .copy(INITIAL_CAMERA)
          .sub(INITIAL_TARGET)
          .multiplyScalar(fit)
          .add(INITIAL_TARGET);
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
    focusedSite = site;
    showDestination();
    view = "orbit";
    controls.enabled = true;
    controls.enableRotate = true;
    controls.enablePan = true;
    camera.up.set(0, 1, 0);
    const localBounds = outposts[site].bounds;
    const bounds = localBounds.clone().translate(outposts[site].group.position);
    const size = bounds.getSize(new THREE.Vector3());
    const distance =
      (1.55 + 1.9 * Math.max(size.x, size.z, size.y)) *
      Math.max(1, 1.15 / camera.aspect);
    controls.minDistance = 2.5;
    bounds.getCenter(controls.target);
    const others = Object.entries(outposts)
      .filter(([id]) => id !== site)
      .map(([, other]) => other.bounds.clone().translate(other.group.position));
    // Check sightlines to both ends of the facade as well as the doorway.
    // Dense neighboring buildings sometimes hide a small site from the south.
    const samples = [];
    for (const x of [0.15, 0.5, 0.85])
      for (const z of [0.15, 0.85])
        for (const y of [0.2, 0.74]) {
          samples.push(
            new THREE.Vector3(
              bounds.min.x + x * size.x,
              bounds.min.y + y * size.y,
              bounds.min.z + z * size.z,
            ),
          );
        }
    let bestScore = Infinity;
    const ray = new THREE.Ray(),
      hit = new THREE.Vector3();
    for (const angle of [
      0.58,
      -0.58,
      1.09,
      -1.09,
      1.75,
      -1.75,
      2.47,
      -2.47,
      Math.PI,
    ]) {
      const position = new THREE.Vector3(Math.sin(angle), 0.73, Math.cos(angle))
        .normalize()
        .multiplyScalar(distance)
        .add(controls.target);
      let score = 0.09 * Math.abs(angle - 0.58);
      for (const point of samples) {
        ray.origin.copy(position);
        ray.direction.subVectors(point, position).normalize();
        const limit = position.distanceToSquared(point);
        if (
          others.some(
            (b) =>
              ray.intersectBox(b, hit) &&
              position.distanceToSquared(hit) < limit,
          )
        )
          score++;
      }
      if (score < bestScore) {
        bestScore = score;
        camera.position.copy(position);
      }
    }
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
    focusedSite = null;
    showDestination();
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
        const frame = frameApproach(),
          ease = 1 - Math.exp(-dt * 3.3);
        camera.position.lerp(frame.position, ease);
        followTarget.lerp(frame.target, ease);
        camera.lookAt(followTarget);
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

  const projectedCorner = new THREE.Vector3();
  function getDestinationScreenBounds() {
    const site = outposts[focusedSite ?? activeStation];
    if (disposed || !site) return null;
    const { min, max } = site.bounds;
    const rect = canvas.getBoundingClientRect();
    const bounds = {
      left: Infinity,
      right: -Infinity,
      top: Infinity,
      bottom: -Infinity,
    };
    for (const x of [min.x, max.x])
      for (const y of [min.y, max.y])
        for (const z of [min.z, max.z]) {
          projectedCorner.set(x, y, z).add(site.group.position).project(camera);
          if (projectedCorner.z < -1 || projectedCorner.z > 1) continue;
          const px = (projectedCorner.x + 1) * rect.width * 0.5,
            py = (1 - projectedCorner.y) * rect.height * 0.5;
          bounds.left = Math.min(px, bounds.left);
          bounds.right = Math.max(px, bounds.right);
          bounds.top = Math.min(py, bounds.top);
          bounds.bottom = Math.max(py, bounds.bottom);
        }
    return Number.isFinite(bounds.left) ? bounds : null;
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
          if (mat.normalMap) textures.add(mat.normalMap);
          if (mat.envMap) textures.add(mat.envMap);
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
    getDestinationScreenBounds,
    renderNow,
    renderFrame,
    dispose,
  };
}
