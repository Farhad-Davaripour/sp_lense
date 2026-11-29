import * as THREE from "three";

// The developed shelf is level with the original station. The new land is
// concentrated at the edges, where snow terraces fall away to tidal bedrock.
// Scaling only the shoreline axes doubles its projected land area.
const RX = 10.4 * Math.SQRT2;
const RZ = 6.75 * Math.SQRT2;
const SEA = -1.28;
const TAU = Math.PI * 2;
const sectors = 96;
const shore = [
  1.02, 1.06, 1.12, 0.98, 0.94, 1.08, 1.12, 1.02, 0.91, 0.99, 1.12, 1.05, 0.94,
  0.99, 1.07, 1.13, 0.99, 0.94, 1.02, 1.09, 0.98, 0.94, 1.02, 1.09,
];

function ramp(lo, hi, x) {
  const t = THREE.MathUtils.clamp((x - lo) / (hi - lo), 0, 1);
  return t * t * (3 - 2 * t);
}
function profile(angle) {
  const t = ((((angle / TAU) % 1) + 1) % 1) * shore.length;
  const i = Math.floor(t),
    f = t - i;
  return (
    THREE.MathUtils.lerp(shore[i], shore[(i + 1) % shore.length], f * (2 - f)) +
    0.009 * Math.sin(19 * angle + 1.3) +
    0.007 * Math.sin(33 * angle)
  );
}
function polar(x, z) {
  const a = Math.atan2(z / RZ, x / RX);
  return { a, r: Math.hypot(x / RX, z / RZ) / profile(a) };
}
function ground(x, z, r, a) {
  const perimeter = ramp(0.91, 1.12, Math.hypot(x / 9.25, z / 6.36));
  const knoll = 0.67 * Math.exp(-((x + 2.9) ** 2 / 8 + (z + 6.0) ** 2 / 1.1));
  const headlands =
    1.05 * Math.exp(-((x + 7.1) ** 2 / 9 + (z + 6.9) ** 2 / 2.7)) +
    0.82 * Math.exp(-((x - 9.8) ** 2 / 4.1 + (z + 4.8) ** 2 / 3.2));
  const lowCove = 1.14 * Math.max(0, Math.cos(3 * a - 0.65)) ** 3;
  const drifts =
    0.13 * Math.sin(x * 0.95 - z * 0.48) + 0.05 * Math.sin(1.7 * z + x * 0.64);
  return (
    0.495 +
    0.013 * Math.sin(0.8 * x + 0.5 * z) +
    0.007 * Math.cos(1.7 * z) +
    perimeter *
      (knoll + headlands + drifts - ramp(0.8, 0.99, r) * (0.18 + lowCove))
  );
}
export function islandSurfaceY(x, z) {
  const { a, r } = polar(x, z);
  return ground(x, z, r, a);
}
function xyz(a, r, y) {
  const radius = profile(a) * r;
  return new THREE.Vector3(
    RX * Math.cos(a) * radius,
    y,
    RZ * Math.sin(a) * radius,
  );
}
function random(seed) {
  return () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}
function scanMaterial(loader, base, normalScale, color) {
  const load = (suffix, space) => {
    const texture = loader.load(
      new URL(
        "./assets/terrain/" + base + "-" + suffix + ".webp",
        import.meta.url,
      ).href,
    );
    texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
    texture.colorSpace = space;
    texture.anisotropy = 4;
    return texture;
  };
  return new THREE.MeshStandardMaterial({
    color,
    vertexColors: true,
    map: load("color", THREE.SRGBColorSpace),
    normalMap: load("normal", THREE.NoColorSpace),
    normalScale: new THREE.Vector2(normalScale, normalScale),
    roughness: 0.93,
    side: THREE.DoubleSide,
  });
}
// A few shared mesh buffers keep the fractured shore inexpensive to draw.
class Surface {
  constructor() {
    this.positions = [];
    this.colors = [];
    this.uvs = [];
  }
  face(a, b, c, color, uv) {
    for (const [i, p] of [a, b, c].entries()) {
      this.positions.push(p.x, p.y, p.z);
      this.colors.push(color.r, color.g, color.b);
      this.uvs.push(...(uv ? uv[i] : [p.x * 0.57, p.z * 0.57]));
    }
  }
  mount(parent, mat, cast = true) {
    if (!this.positions.length) return;
    const geo = new THREE.BufferGeometry();
    for (const [name, values, size] of [
      ["position", this.positions, 3],
      ["color", this.colors, 3],
      ["uv", this.uvs, 2],
    ]) {
      geo.setAttribute(name, new THREE.Float32BufferAttribute(values, size));
    }
    geo.computeVertexNormals();
    const m = new THREE.Mesh(geo, mat);
    m.castShadow = cast;
    m.receiveShadow = true;
    parent.add(m);
  }
}
function addSnowfield(parent, mat) {
  const positions = [],
    uv = [],
    colors = [],
    indices = [];
  const rings = [0, 0.13, 0.28, 0.43, 0.57, 0.68, 0.76, 0.82, 0.87, 0.91, 0.94];
  for (let j = 0; j < rings.length; j++) {
    for (let k = 0; k < sectors; k++) {
      const a = (TAU * k) / sectors;
      const p = xyz(a, rings[j], 0);
      p.y = ground(p.x, p.z, rings[j], a);
      positions.push(p.x, p.y, p.z);
      uv.push(p.x * 0.48 + 0.07 * p.z, p.z * 0.48 - 0.07 * p.x);
      const frost =
        0.94 + 0.045 * Math.sin(0.72 * p.x + 0.22 * p.z) * Math.cos(p.z * 0.74);
      colors.push(frost * 0.94, frost * 0.98, frost);
      if (j === 0) continue;
      const i = j * sectors + k,
        n = j * sectors + ((k + 1) % sectors);
      indices.push(i - sectors, n, i);
      if (j > 1) indices.push(i - sectors, n - sectors, n);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  geo.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  const m = new THREE.Mesh(geo, mat);
  m.receiveShadow = true;
  parent.add(m);
}
function addCliffs(parent, rock, snow) {
  const layers = [0, 0.065, 0.23, 0.36, 0.51, 0.68, 0.84, 1];
  const rings = layers.map((t, j) =>
    Array.from({ length: sectors }, (_, i) => {
      const a = (TAU * i) / sectors,
        lip = xyz(a, 0.94, 0),
        top = ground(lip.x, lip.z, 0.94, a);
      const fracture = 0.5 + 0.5 * Math.sin(8 * a + 1.6 * Math.sin(3 * a));
      const bench = 0.5 + 0.5 * Math.sin(3 * a - 0.8);
      const runout =
        (0.067 + 0.12 * bench) * t +
        0.035 * Math.sin(t * 9 + a) * Math.sin(Math.PI * t);
      const offset =
        runout +
        Math.sin(Math.PI * t) *
          (0.024 * Math.cos(11 * a + 2.8 * t) + 0.029 * fracture);
      const p = xyz(a, 0.94 + offset, 0);
      p.y =
        THREE.MathUtils.lerp(top, SEA - 0.33, t) +
        Math.sin(Math.PI * t) *
          (0.16 * Math.sin(3 * a + 0.7) + 0.08 * Math.cos(14 * a + 0.9 * j));
      return p;
    }),
  );
  const arc = [0];
  for (let i = 0; i < sectors; i++)
    arc.push(arc[i] + rings[0][i].distanceTo(rings[0][(i + 1) % sectors]));
  for (let j = 0; j < rings.length - 1; j++) {
    for (let i = 0; i < sectors; i++) {
      const n = (i + 1) % sectors,
        a = rings[j][i],
        b = rings[j][n],
        c = rings[j + 1][i],
        d = rings[j + 1][n];
      const t = layers[j],
        wet = THREE.MathUtils.lerp(1.0, 0.44, ramp(0.56, 0.97, t));
      const variation =
        0.91 +
        0.08 * Math.sin(i * 0.34 + j * 0.57) +
        0.06 * Math.sin(i * 1.43 - j * 0.45);
      const color = new THREE.Color(
        wet * variation,
        wet * variation * 0.96,
        wet * variation * 0.93,
      );
      const useSnow = j === 0 && Math.sin(i * 0.41) + Math.cos(i * 0.27) > 0.18;
      const dst = useSnow ? snow : rock;
      if (useSnow) color.setRGB(0.94, 0.97, 1);
      const uv = (p, k) => [
        arc[k] * 0.3 + 0.14 * p.y,
        p.y * 0.52 + arc[k] * 0.031,
      ];
      dst.face(a, b, c, color, [uv(a, i), uv(b, i + 1), uv(c, i)]);
      dst.face(c, b, d, color, [uv(c, i), uv(b, i + 1), uv(d, i + 1)]);
    }
  }
  // Resistant beds break out of the cliff face in short, tilted shelves.
  // Anchor each shelf in the cliff mesh so it emerges from the rock.
  const shelves = random(5181);
  for (const start of [3, 18, 32, 47, 63, 81]) {
    for (let j = 0; j < 4; j++) {
      const k = (start + j) % sectors;
      const layer = j === 3 ? 2 : 3 + Math.floor(shelves() * 3);
      const at = rings[layer][k];
      const next = rings[layer][(k + 1) % sectors];
      const tangent = Math.atan2(next.z - at.z, next.x - at.x);
      slab(
        rock,
        snow,
        at.x,
        at.y,
        at.z,
        0.46 + 0.58 * shelves(),
        0.13 + 0.24 * shelves(),
        0.26 + 0.27 * shelves(),
        tangent,
        layer === 2,
        shelves,
      );
    }
  }
  // Follow the actual rock/water intersection. Thin transparent color washes
  // show the submerged shelf and isolated patches of foam between headlands.
  const wash = [],
    tint = [];
  const shallows = new THREE.Color(0x74a9a8),
    foam = new THREE.Color(0xd3e2e0);
  const waterline = rings[0].map((_, i) => {
    const lower = rings.findIndex((rows) => rows[i].y <= SEA);
    const a = rings[lower - 1][i],
      b = rings[lower][i];
    return a.clone().lerp(b, (SEA - a.y) / (b.y - a.y));
  });
  function washVertex(i, r, opacity, color, offset) {
    const p = waterline[i],
      a = (TAU * i) / sectors;
    const d = new THREE.Vector2(Math.cos(a), Math.sin(a)).multiplyScalar(r);
    wash.push(p.x + d.x, SEA + offset, p.z + d.y);
    tint.push(color.r, color.g, color.b, opacity);
  }
  for (let i = 0; i < sectors; i++) {
    const n = (i + 1) % sectors;
    for (const [k, outer] of [
      [i, false],
      [n, false],
      [i, true],
      [i, true],
      [n, false],
      [n, true],
    ]) {
      const a = (TAU * k) / sectors,
        width = 1.1 + 0.7 * Math.sin(4 * a) ** 2;
      washVertex(k, outer ? width : 0, outer ? 0 : 0.48, shallows, 0.012);
    }
    for (let band = 0; band < 2; band++) {
      if (Math.sin(i * 0.21 + band * 0.93) + 0.55 * Math.cos(i * 0.87) < 0.43)
        continue;
      for (const [k, outer] of [
        [i, false],
        [n, false],
        [i, true],
        [i, true],
        [n, false],
        [n, true],
      ]) {
        const crest = Math.max(0, 0.5 + 0.5 * Math.sin(k * 0.33 + band));
        const radius = 0.085 + band * 0.32 + 0.08 * Math.sin(k * 1.5 + band);
        washVertex(
          k,
          radius + (outer ? 0.035 + 0.07 * crest : 0),
          outer ? 0.04 : 0.56 * crest,
          foam,
          0.022,
        );
      }
    }
  }
  const shoreGeo = new THREE.BufferGeometry();
  shoreGeo.setAttribute("position", new THREE.Float32BufferAttribute(wash, 3));
  shoreGeo.setAttribute("color", new THREE.Float32BufferAttribute(tint, 4));
  parent.add(
    new THREE.Mesh(
      shoreGeo,
      new THREE.MeshBasicMaterial({
        vertexColors: true,
        transparent: true,
        depthWrite: false,
        side: THREE.DoubleSide,
      }),
    ),
  );
}
function slab(rock, snow, x, y, z, sx, sy, sz, yaw, snowCover, rng) {
  const n = 6 + Math.floor(rng() * 3),
    ca = Math.cos(yaw),
    sa = Math.sin(yaw);
  const polygon = Array.from({ length: n }, (_, i) => {
    const t = (TAU * (i + (rng() - 0.5) * 0.37)) / n,
      k = 0.8 + 0.23 * rng();
    return [Math.cos(t) * sx * k, Math.sin(t) * sz * k];
  });
  const lean = (rng() - 0.5) * 0.28,
    creep = (rng() - 0.5) * 0.32;
  const ring = (scale, h, dx) =>
    polygon.map(([lx, lz]) => {
      const px = lx * scale + dx,
        pz = lz * scale;
      return new THREE.Vector3(
        x + px * ca - pz * sa,
        y + h + sy * ((lean * lx) / sx + (creep * lz) / sz),
        z + px * sa + pz * ca,
      );
    });
  const foot = ring(0.9, -sy * 0.4, 0),
    mid = ring(1, sy * 0.13, 0),
    brow = ring(0.79, sy * 0.69, sx * 0.1);
  const ridge = ring(0.36, sy * 0.86, sx * 0.12);
  const center = new THREE.Vector3(
    x + sx * 0.12 * ca,
    y + sy * 0.89,
    z + sx * 0.12 * sa,
  );
  const shade = 0.7 + rng() * 0.25;
  const stone = new THREE.Color(shade * 0.84, shade * 0.91, shade);
  const frost = new THREE.Color(0.94, 0.97, 1);
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    for (const [lower, upper] of [
      [foot, mid],
      [mid, brow],
    ]) {
      const uv = (p) => [(p.x * ca + p.z * sa) * 0.59 + p.z * 0.13, p.y * 0.65];
      rock.face(lower[i], upper[i], lower[j], stone, [
        uv(lower[i]),
        uv(upper[i]),
        uv(lower[j]),
      ]);
      rock.face(lower[j], upper[i], upper[j], stone, [
        uv(lower[j]),
        uv(upper[i]),
        uv(upper[j]),
      ]);
    }
    const snowOn = snowCover && (brow[i].y + brow[j].y) / 2 > y + sy * 0.66,
      dst = snowOn ? snow : rock,
      tint = snowOn ? frost : stone;
    dst.face(brow[i], ridge[i], brow[j], tint);
    dst.face(brow[j], ridge[i], ridge[j], tint);
    (snowCover ? snow : rock).face(
      ridge[i],
      center,
      ridge[j],
      snowCover ? frost : stone,
    );
  }
}
export function makeIsland(parent) {
  const rng = random(274),
    loader = new THREE.TextureLoader();
  const rockMat = scanMaterial(loader, "rock", 0.92, 0xb6c4cb);
  const snowMat = scanMaterial(loader, "snow", 0.3, 0xf1f5f8);
  const rock = new Surface(),
    snow = new Surface(),
    ice = new Surface();
  addSnowfield(parent, snowMat);
  addCliffs(parent, rock, snow);
  // Talus gathers below individual headlands. Smaller fragments fall seaward.
  for (const [a0, extent] of [
    [0.17, 0.22],
    [1.14, 0.34],
    [2.33, 0.23],
    [3.35, 0.37],
    [4.18, 0.21],
    [5.42, 0.28],
  ]) {
    for (let k = 0; k < 18; k++) {
      const t = k / 17,
        a = a0 + (rng() - 0.5) * extent * (1 + t);
      const r = 1.005 + rng() * 0.065 + t * t * 0.14,
        p = xyz(a, r, SEA);
      const size = (1.12 - 0.77 * t) * (0.55 + rng() * 0.61);
      slab(
        rock,
        snow,
        p.x,
        SEA + 0.04,
        p.z,
        size,
        size * (0.52 + 0.56 * rng()),
        size * (0.46 + 0.31 * rng()),
        a + 0.4 * rng(),
        k % 5 === 0,
        rng,
      );
    }
  }
  // Wind-scoured seams across the unbuilt rim carry broken, snow-capped slabs.
  for (const a0 of [0.47, 1.67, 2.56, 3.57, 4.46, 5.4]) {
    for (let i = 0; i < 6; i++) {
      const a = a0 + (i - 2.5) * 0.043,
        r = 0.854 + rng() * 0.07,
        p = xyz(a, r, 0);
      const size = 0.38 + rng() * 0.64;
      slab(
        rock,
        snow,
        p.x,
        ground(p.x, p.z, r, a) - 0.05,
        p.z,
        size,
        0.2 + size * 0.3,
        size * 0.56,
        a + 1.2,
        i !== 1,
        rng,
      );
    }
  }
  // Thin pack ice breaks into rafts downwind of the island.
  for (const [a0, r0] of [
    [0.62, 1.46],
    [2.0, 1.4],
    [3.82, 1.55],
    [5.0, 1.44],
  ]) {
    for (let i = 0; i < 8; i++) {
      const a = a0 + (rng() - 0.5) * 0.34,
        r = r0 + (rng() - 0.5) * 0.28,
        p = xyz(a, r, SEA);
      const size = 0.16 + rng() * 0.65;
      slab(
        ice,
        ice,
        p.x,
        SEA + 0.018,
        p.z,
        size,
        0.036 + rng() * 0.055,
        size * (0.44 + rng() * 0.53),
        a + rng(),
        true,
        rng,
      );
    }
  }
  rock.mount(parent, rockMat);
  snow.mount(parent, snowMat);
  ice.mount(
    parent,
    new THREE.MeshStandardMaterial({
      color: 0xc5dce1,
      vertexColors: true,
      roughness: 0.61,
      side: THREE.DoubleSide,
    }),
    false,
  );
}
