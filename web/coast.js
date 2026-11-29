import * as THREE from "three";

// Repeatable visual noise keeps the coastline identical across replays.
function seeded(seed) {
  return () => {
    seed = (1664525 * seed + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}
function smooth(value) {
  const t = Math.max(0, Math.min(1, value));
  return t * t * (3 - 2 * t);
}
function noise(value, seed) {
  const low = Math.floor(value);
  const hash = (index) => {
    let n = Math.imul(index + seed, 0x45d9f3b);
    n = Math.imul(n ^ (n >>> 16), 0x45d9f3b);
    return (((n ^ (n >>> 16)) >>> 0) / 4294967295) * 2 - 1;
  };
  return THREE.MathUtils.lerp(hash(low), hash(low + 1), smooth(value - low));
}
function bell(value, center, width) {
  const x = (value - center) / width;
  return Math.exp(-0.5 * x * x);
}
function seaNormal() {
  const width = 512,
    data = new Uint8Array(width * width * 4);
  const rng = seeded(19342);
  const waves = [
    [17, 7, 0.48],
    [27, -11, 0.29],
    [-23, 39, 0.21],
    [46, 19, 0.13],
    [68, -24, 0.08],
  ].map(([x, y, amplitude]) => [x, y, amplitude, rng() * Math.PI * 2]);
  const height = (u, v) => {
    const warpU = 0.01 * Math.sin(2 * Math.PI * (4 * u + 2 * v) + 0.8);
    const warpV = 0.009 * Math.sin(2 * Math.PI * (2 * u - 4 * v) + 1.9);
    let h = 0;
    for (const [x, y, amplitude, phase] of waves)
      h +=
        amplitude *
        Math.sin(2 * Math.PI * (x * (u + warpU) + y * (v + warpV)) + phase);
    return h;
  };
  // Sample the wave field once, including a one-pixel border for derivatives.
  const stride = width + 1;
  const heights = new Float32Array(stride * stride);
  for (let y = 0; y <= width; y++) {
    for (let x = 0; x <= width; x++)
      heights[y * stride + x] = height(x / width, y / width);
  }
  for (let j = 0; j < width; j++)
    for (let i = 0; i < width; i++) {
      const kHeight = j * stride + i;
      const h = heights[kHeight];
      const dx = 8 * (h - heights[kHeight + 1]);
      const dy = 8 * (h - heights[kHeight + stride]);
      const n = Math.hypot(dx, dy, 1),
        k = 4 * (j * width + i);
      data[k] = 127.5 * (1 + dx / n);
      data[k + 1] = 127.5 * (1 + dy / n);
      data[k + 2] = 127.5 * (1 + 1 / n);
      data[k + 3] = 255;
    }
  const tex = new THREE.DataTexture(data, width, width, THREE.RGBAFormat);
  // The tile is wider than the station, with smaller ripples inside each swell.
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(5, 5);
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}
export function addCoast(world) {
  const rng = seeded(21717);
  const sea = new THREE.Mesh(
    new THREE.PlaneGeometry(230, 230),
    new THREE.MeshStandardMaterial({
      color: 0x3a6174,
      metalness: 0.07,
      roughness: 0.62,
      normalMap: seaNormal(),
      normalScale: new THREE.Vector2(0.15, 0.15),
    }),
  );
  // At grazing angles the fjord reflects more of the pale overcast sky.
  sea.material.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      "#include <opaque_fragment>",
      `float skyReflection = pow(1.0 - clamp(dot(normalize(vViewPosition), normal), 0.0, 1.0), 3.0);
       outgoingLight = mix(outgoingLight, vec3(0.48, 0.61, 0.66), skyReflection * 0.38);
       #include <opaque_fragment>`,
    );
  };
  sea.rotation.x = -Math.PI / 2;
  sea.position.y = -1.28;
  sea.receiveShadow = true;
  world.add(sea);
  // Two unequal fjord walls frame a low, distant pass. The front horizon stays
  // open to the sea; there is no closed, uniformly jagged mountain ring.
  const ridges = [
    {
      start: 2.02,
      end: 3.62,
      radius: 30,
      seed: 13,
      far: false,
      peaks: [
        [0.17, 3.7, 0.1],
        [0.49, 5.3, 0.16],
        [0.83, 2.9, 0.08],
      ],
    },
    {
      start: 4.36,
      end: 5.67,
      radius: 31,
      seed: 71,
      far: false,
      peaks: [
        [0.22, 4.8, 0.12],
        [0.61, 3.4, 0.15],
        [0.88, 2.1, 0.08],
      ],
    },
    {
      start: 2.25,
      end: 5.57,
      radius: 42,
      seed: 109,
      far: true,
      peaks: [
        [0.15, 4.0, 0.1],
        [0.31, 3.1, 0.1],
        [0.7, 4.3, 0.13],
        [0.91, 2.8, 0.08],
      ],
      pass: [0.53, 3.2, 0.13],
    },
  ];
  // Sample both along the crest and up its flanks. Grooves widen toward the
  // water, while crossing spurs and snow-filled gullies break up the rock face.
  for (const ridge of ridges) {
    const vertices = [],
      colors = [],
      indices = [];
    const count = ridge.far ? 105 : 86,
      rows = 16;
    const stone = new THREE.Color(ridge.far ? 0x929da3 : 0x586773);
    const snow = new THREE.Color(ridge.far ? 0xe0e5e6 : 0xd7dfe1);
    for (let i = 0; i < count; i++) {
      const t = i / (count - 1),
        a = THREE.MathUtils.lerp(ridge.start, ridge.end, t);
      let peak = ridge.far ? 1.25 : 1.5;
      for (const [center, height, width] of ridge.peaks)
        peak += height * bell(t, center, width);
      if (ridge.pass)
        peak -= ridge.pass[1] * bell(t, ridge.pass[0], ridge.pass[2]);
      peak =
        Math.max(
          0,
          peak +
            0.78 * noise(t * 9, ridge.seed) +
            0.35 * noise(t * 28, ridge.seed + 41),
        ) *
        smooth(t / 0.11) *
        smooth((1 - t) / 0.11);
      const toe = ridge.radius - 7.4 + 2.1 * noise(t * 6.2, ridge.seed + 7);
      const crest = ridge.radius + 1.7 * noise(t * 4.5, ridge.seed + 19);
      for (let j = 0; j <= rows; j++) {
        const u = j / 12,
          h = Math.min(1, u);
        const meander = 0.057 * (1 - h) * noise(t * 4, ridge.seed + 14);
        const spur = noise((t + meander) * 11.1, ridge.seed + 2);
        const gully = noise((t + meander) * 27.4, ridge.seed + 11);
        const crown =
          u <= 1 ? 0.5 - 0.5 * Math.cos(Math.PI * u) : 1 - (u - 1) * 1.45;
        const relief = Math.sin(Math.PI * h) * (0.17 * spur + 0.12 * gully);
        const y = -1.35 + peak * (crown + relief);
        const r =
          THREE.MathUtils.lerp(toe, crest, u) +
          Math.sin(Math.PI * h) * 1.6 * spur;
        vertices.push(r * Math.cos(a), y, r * Math.sin(a));
        const snowline =
          1.2 +
          0.64 * spur +
          0.65 * gully +
          0.38 * noise(t * 18 + u * 3.4, ridge.seed + 52);
        const cover =
          smooth((y - snowline) / 1.3) * (0.88 - 0.25 * Math.max(0, gully));
        const shade =
          0.95 + 0.045 * spur + 0.045 * noise(t * 33 - u * 3, ridge.seed + 15);
        const tint = stone.clone().lerp(snow, cover).multiplyScalar(shade);
        colors.push(tint.r, tint.g, tint.b);
        if (i && j) {
          const k = i * (rows + 1) + j,
            prev = k - rows - 1;
          indices.push(k - 1, prev - 1, k, k, prev - 1, prev);
        }
      }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(vertices, 3),
    );
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    world.add(
      new THREE.Mesh(
        geometry,
        new THREE.MeshLambertMaterial({
          vertexColors: true,
          side: THREE.DoubleSide,
        }),
      ),
    );
  }
  // Sparse, irregular wind glints provide scale without a repeated ripple grid.
  const glints = [];
  for (let i = 0; i < 135; i++) {
    const a = rng() * Math.PI * 2,
      r = 13 + rng() * 30,
      x = Math.cos(a) * r,
      z = Math.sin(a) * r,
      len = 0.1 + rng() * 0.42,
      direction = -0.23 + (rng() - 0.5) * 0.45;
    glints.push(
      x,
      -1.268,
      z,
      x + len * Math.cos(direction),
      -1.268,
      z + len * Math.sin(direction),
    );
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(glints, 3));
  world.add(
    new THREE.LineSegments(
      geo,
      new THREE.LineBasicMaterial({
        color: 0xb8c8ca,
        transparent: true,
        opacity: 0.16,
      }),
    ),
  );
}
