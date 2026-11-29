import * as THREE from "three";

function canvasTexture(canvas) {
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
}

// Neutral reflectance tiles let each site use its own painted finish.
function sidingTexture(kind) {
  const size = 256,
    canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  const image = ctx.createImageData(size, size);
  let seed = 917;
  const noise = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const grain = Array.from({ length: 32 }, () => noise());
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const fleck = noise(),
        weather =
          3 * Math.sin(x * 0.098 + y * 0.014) +
          3 * Math.cos(y * 0.074 - x * 0.026);
      let tint = 237 + weather + fleck * 10;
      if (kind === "brick") {
        const row = Math.floor(y / 18),
          col = Math.floor((x + (row % 2) * 24) / 48);
        const joint = y % 18 < 2 || (x + (row % 2) * 24) % 48 < 2;
        tint = joint
          ? 172 + fleck * 20
          : 201 + grain[(row * 7 + col) % 32] * 35 + fleck * 19;
      } else if (kind === "metal") {
        const fold = x % 16;
        tint =
          218 + 16 * Math.cos((fold / 16) * Math.PI * 2) + weather + fleck * 7;
        if (y % 128 === 0) tint -= 23;
      } else if (kind === "timber") {
        const board = Math.floor(y / 16);
        tint =
          210 +
          21 * grain[board] +
          weather +
          7 * Math.sin(y * 0.8 + Math.sin(x * 0.035)) +
          fleck * 11;
        if (y % 16 < 2) tint -= 38;
      } else if (kind === "roof") {
        tint = 224 + weather + fleck * 9;
        if (x % 48 < 3) tint -= 37;
        else if (x % 48 === 3) tint += 24;
      } else {
        tint = 221 + weather + fleck * 19 - (fleck > 0.989 ? 30 : 0);
      }
      const i = (y * size + x) * 4;
      image.data[i] = image.data[i + 1] = image.data[i + 2] = tint;
      image.data[i + 3] = 255;
    }
  }
  ctx.putImageData(image, 0, 0);
  const texture = canvasTexture(canvas);
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  return texture;
}

// An overcast sky, dark shoreline and snow form the local reflection used by glazing and polished hardware.
function coastalReflection() {
  const width = 128,
    height = 64,
    data = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      const elevation = (y / (height - 1)) * Math.PI - Math.PI / 2,
        longitude = (x / width) * 2 * Math.PI;
      const ridge =
        0.055 +
        0.065 * Math.sin(longitude * 3) +
        0.035 * Math.sin(longitude * 9);
      const sky = elevation > ridge,
        water = elevation < -0.1;
      const band = sky ? Math.max(0, 1 - elevation * 0.66) : 0;
      const light = sky
        ? 0.68 + 0.25 * band
        : water
          ? 0.25 + 0.19 * Math.abs(Math.sin(elevation))
          : 0.16;
      const i = 4 * (x + y * width);
      for (let c = 0; c < 3; c++)
        data[i + c] = Math.round(
          255 * Math.min(1, light * (1 + (c - 1) * 0.063)),
        );
      data[i + 3] = 255;
    }
  const map = new THREE.DataTexture(data, width, height, THREE.RGBAFormat);
  map.mapping = THREE.EquirectangularReflectionMapping;
  map.colorSpace = THREE.SRGBColorSpace;
  map.minFilter = map.magFilter = THREE.LinearFilter;
  map.needsUpdate = true;
  return map;
}

export function createBuildingKit() {
  const reflection = coastalReflection();
  const surfaces = new Map(),
    materials = new Map();
  function mat(color, options = {}) {
    const key = JSON.stringify([color, options]);
    if (!materials.has(key))
      materials.set(
        key,
        new THREE.MeshStandardMaterial({
          color,
          roughness: 0.68,
          metalness: 0.08,
          ...(options.roughness < 0.5
            ? { envMap: reflection, envMapIntensity: 0.65 }
            : {}),
          ...options,
        }),
      );
    return materials.get(key);
  }
  function finish(kind, color) {
    const key = kind + ":" + color;
    if (!materials.has(key)) {
      if (!surfaces.has(kind)) surfaces.set(kind, sidingTexture(kind));
      const map = surfaces.get(kind);
      const m = new THREE.MeshStandardMaterial({
        color,
        map,
        bumpMap: map,
        bumpScale: kind === "brick" ? 0.009 : 0.004,
        metalness: kind === "metal" || kind === "roof" ? 0.22 : 0.03,
        roughness: kind === "metal" ? 0.54 : 0.81,
      });
      m.userData.facadeTile = true;
      materials.set(key, m);
    }
    return materials.get(key);
  }
  function add(group, geometry, material, p) {
    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.set(...p);
    group.add(mesh);
    mesh.castShadow = mesh.receiveShadow = true;
    return mesh;
  }
  function box(group, dimensions, position, material) {
    return add(group, new THREE.BoxGeometry(...dimensions), material, position);
  }
  function cylinder(
    group,
    top,
    bottom,
    height,
    position,
    material,
    segments = 12,
  ) {
    return add(
      group,
      new THREE.CylinderGeometry(top, bottom, height, segments),
      material,
      position,
    );
  }
  function beam(group, start, end, radius, material, segments = 6) {
    const a = new THREE.Vector3(...start),
      b = new THREE.Vector3(...end);
    const axis = b.clone().sub(a);
    const m = cylinder(
      group,
      radius,
      radius,
      axis.length(),
      a.addScaledVector(axis, 0.5).toArray(),
      material,
      segments,
    );
    m.quaternion.setFromUnitVectors(
      new THREE.Vector3(0, 1, 0),
      axis.normalize(),
    );
    return m;
  }
  function sign(
    group,
    text,
    position,
    width,
    height,
    { background = "#26333b", ink = "#f7f3df", yaw = 0 } = {},
  ) {
    const canvas = document.createElement("canvas");
    canvas.width = 512;
    canvas.height = Math.max(
      60,
      Math.min(200, Math.round((512 * height) / width)),
    );
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = background;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = ink;
    ctx.font =
      "bold " + Math.round(canvas.height * 0.71) + "px Arial, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, 256, canvas.height * 0.53, 475);
    const m = add(
      group,
      new THREE.PlaneGeometry(width, height),
      new THREE.MeshBasicMaterial({
        map: canvasTexture(canvas),
        toneMapped: false,
      }),
      position,
    );
    m.rotation.y = yaw;
    m.castShadow = false;
    return m;
  }
  return { mat, finish, box, cylinder, beam, sign };
}

// Bake stationary details once. Cladding uses the same physical module on a
// narrow annex as on a wide facade, and fittings with one finish share a draw.
export function batchBuilding(root) {
  root.updateWorldMatrix(true, true);
  const inverse = new THREE.Matrix4().copy(root.matrixWorld).invert();
  const buckets = new Map(),
    sources = new Set(),
    baked = [];
  root.traverse((mesh) => {
    if (!mesh.isMesh || Array.isArray(mesh.material)) return;
    const { geometry, material } = mesh;
    const pos = geometry.getAttribute("position"),
      normal = geometry.getAttribute("normal"),
      uv = geometry.getAttribute("uv");
    if (!pos || !normal) return;
    if (!buckets.has(material))
      buckets.set(material, { p: [], n: [], uv: [], index: [], casts: false });
    const out = buckets.get(material),
      base = out.p.length / 3;
    const transform = new THREE.Matrix4().multiplyMatrices(
      inverse,
      mesh.matrixWorld,
    );
    const normals = new THREE.Matrix3().getNormalMatrix(transform);
    const v = new THREE.Vector3(),
      n = new THREE.Vector3();
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i);
      n.fromBufferAttribute(normal, i);
      if (material.userData.facadeTile && geometry.type === "BoxGeometry") {
        const ax = Math.abs(n.x),
          ay = Math.abs(n.y);
        if (ay > 0.7) out.uv.push(v.x / 0.95, v.z / 0.95);
        else out.uv.push((ax > 0.7 ? v.z : v.x) / 0.95, v.y / 0.95);
      } else out.uv.push(uv?.getX(i) ?? 0, uv?.getY(i) ?? 0);
      v.applyMatrix4(transform);
      n.applyNormalMatrix(normals);
      out.p.push(v.x, v.y, v.z);
      out.n.push(n.x, n.y, n.z);
    }
    const count = geometry.index?.count ?? pos.count;
    for (let j = 0; j < count; j++)
      out.index.push(base + (geometry.index?.getX(j) ?? j));
    out.casts ||= mesh.castShadow;
    baked.push(mesh);
    sources.add(geometry);
  });
  for (const mesh of baked) mesh.removeFromParent();
  for (const geom of sources) geom.dispose();
  for (const [mat, out] of buckets) {
    const geometry = new THREE.BufferGeometry();
    for (const [k, attr, size] of [
      ["position", out.p, 3],
      ["normal", out.n, 3],
      ["uv", out.uv, 2],
    ])
      geometry.setAttribute(k, new THREE.Float32BufferAttribute(attr, size));
    geometry.setIndex(out.index);
    geometry.computeBoundingSphere();
    const m = new THREE.Mesh(geometry, mat);
    m.castShadow = out.casts;
    m.receiveShadow = true;
    root.add(m);
  }
}
