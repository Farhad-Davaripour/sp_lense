import * as THREE from "three";

// Repeatable visual noise keeps the coastline identical across replays.
function seeded(seed) {
  return () => {
    seed = (1664525 * seed + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}
function seaNormal() {
  const width = 256,
    data = new Uint8Array(width * width * 4);
  const height = (x, y) =>
    Math.sin(
      2 * Math.PI * (3 * x + 11 * y) +
        0.8 * Math.sin(2 * Math.PI * (2 * x - y)),
    ) +
    0.42 * Math.sin(2 * Math.PI * (7 * x + 17 * y)) +
    0.18 * Math.sin(2 * Math.PI * (-5 * x + 29 * y));
  for (let j = 0; j < width; j++)
    for (let i = 0; i < width; i++) {
      const x = i / width,
        y = j / width,
        h = height(x, y),
        dx = 2 * (h - height(x + 1 / width, y)),
        dy = 2 * (h - height(x, y + 1 / width));
      const n = Math.hypot(dx, dy, 1),
        k = 4 * (j * width + i);
      data[k] = 127.5 * (1 + dx / n);
      data[k + 1] = 127.5 * (1 + dy / n);
      data[k + 2] = 127.5 * (1 + 1 / n);
      data[k + 3] = 255;
    }
  const tex = new THREE.DataTexture(data, width, width, THREE.RGBAFormat);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(30, 30);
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
      color: 0x275659,
      metalness: 0.16,
      roughness: 0.43,
      normalMap: seaNormal(),
      normalScale: new THREE.Vector2(0.34, 0.34),
    }),
  );
  sea.rotation.x = -Math.PI / 2;
  sea.position.y = -1.28;
  sea.receiveShadow = true;
  world.add(sea);
  // Overlapping mountain ridges define a distant horizon in every camera direction.
  for (let layer = 0; layer < 2; layer++) {
    const vertices = [],
      colors = [],
      count = 110,
      radius = 32 + layer * 14;
    const ring = Array.from({ length: count }, (_, i) => {
      const a = (i * 2 * Math.PI) / count,
        r = radius + 1.7 * Math.sin(3 * a + layer) + rng() * 1.6;
      const peak =
        1.6 +
        1.4 * Math.sin(3 * a + layer) ** 2 +
        1.8 * Math.abs(Math.sin(9 * a + layer)) +
        rng() * 1.3 +
        layer * 1.7;
      return [
        [r - 3.6, -1.38],
        [r - 1.2, peak * 0.37],
        [r, peak],
        [r + 2, peak * 0.68],
      ].map(([d, y]) => [d * Math.cos(a), y, d * Math.sin(a)]);
    });
    const face = (a, b, c, tone) => {
      const col = new THREE.Color(tone).multiplyScalar(0.86 + rng() * 0.2);
      vertices.push(...a, ...b, ...c);
      for (let k = 0; k < 3; k++) colors.push(col.r, col.g, col.b);
    };
    for (let i = 0; i < count; i++) {
      const a = ring[i],
        b = ring[(i + 1) % count];
      for (let j = 0; j < 3; j++) {
        const low = layer ? 0x8c9e9f : 0x697b7f,
          ice = layer ? 0xcbd6d1 : 0xb9c9c9;
        face(a[j], b[j], a[j + 1], j === 0 ? low : ice);
        face(
          b[j],
          b[j + 1],
          a[j + 1],
          j === 0 || (j === 1 && i % 4 === 0) ? low : 0xdde5df,
        );
      }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(vertices, 3),
    );
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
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
  // Wind streaks and isolated floes provide scale between the near shore and the ridges.
  const glints = [];
  for (let i = 0; i < 260; i++) {
    const a = rng() * Math.PI * 2,
      r = 10 + rng() * 24,
      x = Math.cos(a) * r,
      z = Math.sin(a) * r,
      len = 0.15 + rng() * 0.9;
    glints.push(x, -1.265, z, x + len, -1.265, z + 0.1 * len);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(glints, 3));
  world.add(
    new THREE.LineSegments(
      geo,
      new THREE.LineBasicMaterial({
        color: 0xb6d0c9,
        transparent: true,
        opacity: 0.32,
      }),
    ),
  );
}
