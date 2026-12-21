// Arctic Relay field robots. Metres above the road; forward is local +Z.
import * as T from "three";

const TAU = Math.PI * 2,
  V = (...a) => new T.Vector3(...a);
const coat = (color, metalness = 0.13, roughness = 0.46) =>
  new T.MeshStandardMaterial({ color, metalness, roughness });
const led = (color, power = 1.1) =>
  new T.MeshStandardMaterial({
    color,
    emissive: color,
    emissiveIntensity: power,
    roughness: 0.22,
  });
const place = (p, o, x = 0, y = 0, z = 0) => {
  p.add(o);
  o.position.set(x, y, z);
  return o;
};
const group = (p, ...xyz) => place(p, new T.Group(), ...xyz);
function part(p, g, m, ...xyz) {
  const o = place(p, new T.Mesh(g, m), ...xyz);
  o.castShadow = o.receiveShadow = true;
  return o;
}
function shape(p, m, rows, axis = "z") {
  // Rings of clipped rectangles. Consecutive sections give each shell a taper and a chamfer.
  const vertices = [],
    indices = [];
  for (const [d, w, h, cut, dy = 0, dx = 0] of rows) {
    const a = w / 2,
      b = h / 2,
      r = Math.min(cut, a * 0.98, b * 0.98);
    for (const [x, y] of [
      [-a + r, -b],
      [a - r, -b],
      [a, -b + r],
      [a, b - r],
      [a - r, b],
      [-a + r, b],
      [-a, b - r],
      [-a, -b + r],
    ]) {
      if (axis === "z") vertices.push(x + dx, y + dy, d);
      else vertices.push(x + dx, d, -y + dy);
    }
  }
  const end = (rows.length - 1) * 8;
  for (let i = 0; i < end; i++) {
    const j = i % 8 === 7 ? i - 7 : i + 1;
    indices.push(i, j, j + 8, i, j + 8, i + 8);
  }
  for (let j = 1; j < 7; j++)
    indices.push(0, j + 1, j, end, end + j, end + j + 1);
  const g = new T.BufferGeometry();
  g.setAttribute("position", new T.Float32BufferAttribute(vertices, 3));
  g.setIndex(indices);
  const flat = g.toNonIndexed();
  g.dispose();
  flat.computeVertexNormals();
  return part(p, flat, m);
}
function block(p, m, x, y, z, w, h, d, r = 0.045) {
  const c = Math.min(r, h * 0.34, w * 0.34, d * 0.34),
    a = d / 2;
  const o = shape(p, m, [
    [-a, w - c * 1.3, h - c * 1.3, 0.56 * c],
    [-a + c, w, h, c],
    [a - c, w, h, c],
    [a, w - c * 1.3, h - c * 1.3, 0.56 * c],
  ]);
  o.position.set(x, y, z);
  return o;
}
function cyl(p, m, x, y, z, r, h, axis = "y", rTop = r, n = 16) {
  const o = part(p, new T.CylinderGeometry(rTop, r, h, n), m, x, y, z);
  if (axis === "z") o.rotation.x = Math.PI / 2;
  if (axis === "x") o.rotation.z = Math.PI / 2;
  return o;
}
function orb(p, m, x, y, z, r, s = 1, q = 1) {
  const o = part(p, new T.SphereGeometry(r, 20, 14), m, x, y, z);
  o.scale.set(1, s, q);
  return o;
}
function strut(p, m, a, b, r, end = r) {
  const v = V(...b).sub(V(...a)),
    c = v
      .clone()
      .multiplyScalar(0.5)
      .add(V(...a));
  const s = cyl(p, m, c.x, c.y, c.z, r, v.length(), "y", end, 10);
  s.quaternion.setFromUnitVectors(V(0, 1, 0), v.normalize());
  return s;
}
function hoop(p, m, x, y, z, r, t) {
  return part(p, new T.TorusGeometry(r, t, 10, 40), m, x, y, z);
}
function paints() {
  return {
    ink: coat(0x18212b, 0.36),
    joint: coat(0x374251, 0.4),
    sole: coat(0x10181d, 0.02, 0.87),
    steel: coat(0x8694a1, 0.52),
    black: coat(0x092333, 0.2, 0.2),
    light: led(0x31efff, 1.3),
    white: led(0xecffff, 1.21),
    ice: coat(0xe1eee9),
    gold: coat(0xffbb16, 0.1, 0.37),
    ginger: coat(0xe77504),
    royal: coat(0x1853bf),
    blue: coat(0x287cfa, 0.15),
    orange: coat(0xff8112),
    red: led(0xff3520),
    ivory: coat(0xfff2df),
    plum: coat(0x63357d),
    lilac: led(0xdf70ff),
    teal: coat(0x0b797c, 0.28),
    brass: coat(0xeab55a, 0.52, 0.31),
    glass: coat(0x12c7c2, 0.42, 0.17),
  };
}
function eye(p, c, x, y, z, r, light = c.light) {
  cyl(p, c.ink, x, y, z, r * 1.26, 0.05, "z");
  cyl(p, c.joint, x, y, z + 0.022, r * 1.04, 0.02, "z");
  orb(p, light, x, y, z + 0.04, r * 0.77, 1, 0.46);
  orb(p, c.white, x - r * 0.2, y + r * 0.24, z + 0.04 + 0.35 * r, r * 0.23);
}
function makeFox(parent, c) {
  const root = group(parent),
    body = group(root, 0, 0.7, 0);
  shape(body, c.gold, [
    [-0.65, 0.48, 0.27, 0.07, 0.04],
    [-0.5, 0.65, 0.42, 0.1, 0.01],
    [-0.24, 0.56, 0.34, 0.07],
    [0.2, 0.59, 0.35, 0.06],
    [0.5, 0.67, 0.45, 0.1, 0.03],
    [0.61, 0.48, 0.32, 0.08, 0.03],
  ]);
  block(body, c.ink, 0, -0.155, 0, 0.45, 0.15, 1.04);
  for (const [z, y, w] of [
    [-0.4, 0.225, 0.38],
    [-0.064, 0.195, 0.46],
    [0.277, 0.225, 0.46],
  ])
    block(body, c.ink, 0, y, z, w, 0.075, 0.366, 0.034).rotation.x = -0.1;
  const tail = group(body, 0, 0.08, -0.55);
  shape(tail, c.gold, [
    [-0.59, 0.15, 0.1, 0.03, 0.28],
    [-0.35, 0.286, 0.2, 0.05, 0.16],
    [-0.15, 0.18, 0.112, 0.03, 0.043],
    [0.012, 0.12, 0.12, 0.024, 0],
  ]);
  shape(tail, c.ink, [
    [-0.18, 0.2, 0.14, 0.03, 0.05],
    [0.05, 0.145, 0.15, 0.02, 0],
  ]);
  strut(body, c.ink, [0, 0.095, 0.4], [0, 0.435, 0.643], 0.2, 0.145);
  strut(body, c.ginger, [0, 0.125, 0.475], [0, 0.39, 0.62], 0.162, 0.162);
  const head = group(body, 0, 0.456, 0.675);
  shape(head, c.gold, [
    [-0.3, 0.47, 0.31, 0.07, 0.03],
    [-0.14, 0.77, 0.46, 0.125, 0.03],
    [0.15, 0.775, 0.435, 0.12, 0.02],
    [0.325, 0.66, 0.34, 0.102, 0],
  ]);
  block(head, c.ink, 0, -0.016, 0.306, 0.661, 0.329, 0.19, 0.088);
  block(head, c.black, 0, -0.015, 0.398, 0.554, 0.248, 0.045, 0.022);
  const ears = [],
    legs = [];
  for (const s of [-1, 1]) {
    eye(head, c, s * 0.148, -0.012, 0.426, 0.09);
    const ear = group(head, s * 0.22, 0.183, -0.066);
    shape(
      ear,
      c.gold,
      [
        [0, 0.236, 0.208, 0.043, 0],
        [0.22, 0.157, 0.135, 0.025, -0.036],
        [0.37, 0.058, 0.07, 0.012, -0.072],
      ],
      "y",
    );
    shape(
      ear,
      c.ink,
      [
        [0.198, 0.175, 0.162, 0.029, -0.031],
        [0.43, 0.026, 0.033, 0.007, -0.083],
      ],
      "y",
    );
    ear.rotation.z = -s * 0.135;
    ears.push(ear);
    cyl(head, c.ginger, s * 0.364, 0.02, -0.022, 0.114, 0.054, "x");
    cyl(head, c.ink, s * 0.389, 0.02, -0.022, 0.069, 0.034, "x");
    for (const z of [-1, 1]) {
      const hip = group(root, s * 0.323, 0.695, z * 0.425);
      cyl(hip, c.ink, 0, 0, 0, 0.146, 0.202, "x");
      const thigh = group(hip),
        shin = group(thigh, 0, -0.41, 0),
        paw = group(shin, 0, -0.4, 0);
      block(thigh, c.gold, 0, -0.135, 0, 0.195, 0.411, 0.25, 0.082);
      block(thigh, c.joint, 0, -0.306, 0, 0.129, 0.24, 0.147);
      cyl(shin, c.ink, 0, 0, 0, 0.105, 0.185, "x");
      cyl(shin, c.steel, s * 0.096, 0, 0, 0.066, 0.014, "x");
      cyl(shin, c.joint, s * 0.106, 0, 0, 0.041, 0.015, "x");
      strut(shin, c.ink, [0, -0.035, 0], [0, -0.389, 0], 0.078, 0.057);
      block(shin, c.joint, 0, -0.17, 0, 0.116, 0.198, 0.142);
      block(paw, c.ink, 0, 0.027, 0.031, 0.183, 0.119, 0.212);
      block(paw, c.sole, 0, -0.024, 0.046, 0.21, 0.064, 0.249, 0.02);
      legs.push({ s, z, hip, thigh, shin, paw });
    }
  }
  return {
    root,
    headHeight: 1.8,
    pose(t, dist, speed) {
      const phase = (dist * TAU) / 1.0,
        m = Math.min(1, speed * 1.4);
      body.position.y =
        0.7 + 0.01 * Math.sin(t * 2.6) + m * 0.029 * Math.cos(2 * phase);
      body.rotation.z = 0.023 * m * Math.sin(phase);
      tail.rotation.y = 0.22 * Math.sin(t * 3.3 + phase * 0.27);
      tail.rotation.x = 0.09 + 0.16 * Math.sin(t * 2.4 + phase * 0.31);
      head.rotation.x =
        -0.13 + 0.036 * Math.sin(phase * 2) * m - 0.055 * Math.sin(t * 2.1);
      head.rotation.y = (1 - m) * 0.26 * Math.sin(t * 1.7);
      ears.forEach(
        (e, i) => (e.rotation.x = -0.08 + Math.sin(t * 3 + i * 0.74) * 0.069),
      );
      for (const leg of legs) {
        const { s, z, hip, thigh, shin, paw } = leg;
        const a = phase + (s * z > 0 ? 0 : Math.PI),
          step = Math.sin(a) * 0.226 * m;
        const lift = 0.124 * m * Math.max(0, Math.cos(a));
        hip.position.y = body.position.y;
        const y = hip.position.y - 0.055 - lift,
          f = step + z * 0.063;
        const angle = -Math.acos(
          T.MathUtils.clamp(
            (y * y + f * f - 0.41 * 0.41 - 0.4 * 0.4) / (0.82 * 0.4),
            -0.99,
            0.99,
          ),
        );
        thigh.rotation.x =
          -Math.atan2(f, y) -
          Math.atan2(0.4 * Math.sin(angle), 0.41 + 0.4 * Math.cos(angle));
        shin.rotation.x = angle;
        paw.rotation.x = -angle - thigh.rotation.x;
      }
    },
  };
}
function makeSnowcat(parent, c) {
  const root = group(parent),
    body = group(root),
    tracks = [],
    rollers = [];
  block(body, c.ink, 0, 0.342, 0, 1.25, 0.39, 1.32, 0.095);
  block(body, c.royal, 0, 0.565, 0, 1.404, 0.244, 1.556, 0.074);
  shape(
    body,
    c.royal,
    [
      [0.615, 1.27, 1.48, 0.149, 0],
      [0.861, 1.18, 1.38, 0.155, -0.015],
      [1.182, 1.04, 1.01, 0.155, -0.058],
      [1.248, 0.952, 0.936, 0.131, -0.058],
    ],
    "y",
  );
  shape(
    body,
    c.black,
    [
      [0.813, 1.232, 0.966, 0.163, 0.22],
      [1.16, 1.064, 0.749, 0.138, 0.124],
    ],
    "y",
  );
  const face = group(body, 0, 0.978, 0.611);
  face.rotation.x = 0.548;
  for (const s of [-1, 1]) {
    eye(face, c, s * 0.197, 0, 0.0, 0.084);
    block(body, c.blue, s * 0.577, 0.81, -0.367, 0.129, 0.275, 0.422);
    block(body, c.orange, s * 0.61, 0.806, -0.27, 0.101, 0.273, 0.157, 0.017);
    block(body, c.ink, s * 0.431, 0.623, 0.753, 0.28, 0.134, 0.076);
    for (let j = -1; j <= 1; j++)
      block(
        body,
        c.white,
        s * 0.431 + j * 0.068,
        0.626,
        0.794,
        0.049,
        0.064,
        0.014,
        0.005,
      );
    strut(
      body,
      c.orange,
      [s * 0.38, 0.396, 0.794],
      [s * 0.512, 0.498, 0.727],
      0.045,
    );
    strut(
      body,
      c.orange,
      [s * 0.3, 1.212, -0.335],
      [s * 0.3, 1.346, -0.293],
      0.037,
    );
    strut(
      body,
      c.orange,
      [s * 0.3, 1.346, -0.293],
      [s * 0.3, 1.346, 0.204],
      0.037,
    );
    strut(
      body,
      c.orange,
      [s * 0.3, 1.346, 0.204],
      [s * 0.3, 1.2, 0.312],
      0.037,
    );
    block(body, c.red, s * 0.432, 0.56, -0.786, 0.221, 0.062, 0.024, 0.01);
    const x = s * 0.554;
    block(root, c.sole, x, 0.299, 0, 0.319, 0.453, 0.997, 0.13);
    for (let n = -1; n < 2; n++) {
      const z = n * 0.485;
      cyl(root, c.sole, x, 0.297, z, 0.261, 0.327, "x");
      const axle = group(root, x + s * 0.169, 0.297, z);
      cyl(axle, c.joint, 0, 0, 0, 0.184, 0.034, "x");
      cyl(axle, c.royal, s * 0.013, 0, 0, 0.109, 0.032, "x");
      cyl(axle, c.steel, s * 0.031, 0, 0, 0.051, 0.025, "x");
      for (let j = 0; j < 4; j++)
        cyl(
          axle,
          c.ink,
          s * 0.025,
          Math.sin(j * 1.57) * 0.142,
          Math.cos(j * 1.57) * 0.142,
          0.02,
          0.012,
          "x",
          0.02,
          7,
        );
      rollers.push(axle);
    }
    block(root, c.ink, x + s * 0.185, 0.32, 0, 0.053, 0.118, 1.01);
    for (let i = 0; i < 26; i++) {
      const shoe = block(root, c.sole, x, 0.297, 0, 0.354, 0.065, 0.127, 0.018);
      tracks.push({ shoe, i });
    }
  }
  block(body, c.orange, 0, 0.4, 0.808, 0.817, 0.086, 0.086, 0.025);
  for (const z of [-0.294, 0.205])
    strut(body, c.orange, [-0.3, 1.345, z], [0.3, 1.345, z], 0.039);
  const pack = block(
    body,
    c.orange,
    0,
    0.909,
    -0.636,
    0.395,
    0.4,
    0.074,
    0.029,
  );
  pack.rotation.x = 0.428;
  for (const s of [-1, 1])
    for (let i = 0; i < 3; i++)
      block(
        body,
        c.ink,
        s * 0.407,
        0.748 + i * 0.046,
        -0.747 + i * 0.009,
        0.155,
        0.022,
        0.035,
        0.007,
      );
  return {
    root,
    headHeight: 1.4,
    pose(t, dist, speed) {
      const r = 0.263,
        length = 1.94 + TAU * r;
      for (const { shoe, i } of tracks) {
        let u = ((((i * length) / 26 + dist) % length) + length) % length,
          a = 0,
          z = 0;
        if (u < 0.97) z = -0.485 + u;
        else if (u < 0.97 + Math.PI * r) {
          a = (u - 0.97) / r;
          z = 0.485 + r * Math.sin(a);
        } else if (u < 1.94 + Math.PI * r) {
          a = Math.PI;
          z = 0.485 - (u - 0.97 - Math.PI * r);
        } else {
          a = Math.PI + (u - 1.94 - Math.PI * r) / r;
          z = -0.485 + r * Math.sin(a);
        }
        shoe.rotation.x = a;
        shoe.position.y = 0.297 + r * Math.cos(a);
        shoe.position.z = z;
      }
      rollers.forEach((o) => (o.rotation.x = dist / r));
      body.position.y = 0.005 * Math.sin(28 * dist) * Math.min(1, speed);
    },
  };
}

function makeAtlas(parent, c) {
  const root = group(parent),
    body = group(root, 0, 0.912, 0);
  block(body, c.ink, 0, -0.023, 0, 0.695, 0.268, 0.5, 0.086);
  shape(
    body,
    c.ivory,
    [
      [0.061, 0.659, 0.481, 0.103],
      [0.359, 0.916, 0.609, 0.135],
      [0.546, 0.705, 0.54, 0.119],
    ],
    "y",
  );
  for (const y of [0.224, 0.3])
    block(body, c.ink, 0, y, 0.296, 0.273, 0.033, 0.03, 0.01);
  const helm = group(body, 0, 0.873, 0.026);
  block(helm, c.ivory, 0, 0, 0, 0.709, 0.645, 0.656, 0.179);
  block(helm, c.plum, -0.156, 0.016, 0, 0.094, 0.65, 0.587, 0.026);
  cyl(helm, c.ink, 0, 0, 0.285, 0.297, 0.19, "z");
  cyl(helm, c.plum, 0, 0, 0.381, 0.239, 0.032, "z");
  orb(helm, c.plum, 0, 0, 0.395, 0.209, 1, 0.42);
  hoop(helm, c.lilac, 0, 0, 0.463, 0.151, 0.022);
  orb(helm, c.lilac, -0.035, 0.05, 0.468, 0.073);
  const legs = [];
  for (const s of [-1, 1]) {
    const backpack = group(body, s * 0.201, 0.421, -0.448);
    block(backpack, c.plum, 0, 0, 0, 0.387, 0.787, 0.392, 0.091);
    block(backpack, c.lilac, 0, 0, -0.205, 0.061, 0.407, 0.03, 0.014);
    for (const j of [-1, 1])
      block(backpack, c.ink, 0, j * 0.329, 0, 0.364, 0.124, 0.367);
    const hip = group(root, s * 0.247, 0.889, 0),
      shin = group(hip, 0, -0.36, 0.066);
    block(hip, c.joint, 0, -0.143, 0, 0.274, 0.4, 0.289);
    block(hip, c.plum, 0, -0.151, 0.07, 0.306, 0.284, 0.26);
    cyl(shin, c.ink, 0, 0, 0, 0.129, 0.35, "x");
    block(shin, c.ivory, 0, -0.206, -0.05, 0.33, 0.366, 0.338, 0.089);
    block(shin, c.plum, 0, -0.343, 0.08, 0.367, 0.19, 0.537);
    block(shin, c.sole, 0, -0.477, 0.073, 0.375, 0.099, 0.545);
    const arm = group(body, s * 0.529, 0.379, 0);
    block(arm, c.ivory, s * 0.052, 0.008, 0, 0.413, 0.398, 0.463, 0.119);
    strut(arm, c.ink, [s * 0.037, 0, 0], [s * 0.205, -0.612, 0.086], 0.124);
    block(
      arm,
      c.ivory,
      s * 0.164,
      -0.431,
      0.088,
      0.323,
      0.418,
      0.361,
      0.078,
    ).rotation.z = s * 0.166;
    block(
      arm,
      c.plum,
      s * 0.19,
      -0.561,
      0.109,
      0.346,
      0.119,
      0.37,
      0.037,
    ).rotation.z = s * 0.166;
    block(arm, c.ink, s * 0.22, -0.733, 0.139, 0.265, 0.218, 0.27, 0.062);
    for (let i = 0; i < 3; i++)
      block(
        arm,
        c.joint,
        s * (0.121 + i * 0.093),
        -0.781,
        0.235,
        0.082,
        0.192,
        0.128,
        0.025,
      );
    legs.push({ s, hip, shin, arm });
  }
  block(body, c.ink, 0, 0.89, -0.445, 0.421, 0.096, 0.124);
  return {
    root,
    headHeight: 2.123,
    pose(t, dist, speed) {
      const m = Math.min(1, speed * 1.4),
        ph = (dist * TAU) / 1.12;
      body.position.y = 0.914 + 0.026 * Math.sin(ph * 2) * m;
      helm.rotation.y = Math.sin(t * 1.34) * 0.148;
      for (const { s, hip, shin, arm } of legs) {
        hip.rotation.x = s * 0.332 * Math.sin(ph) * m;
        shin.rotation.x = 0.382 * Math.max(0, -s * Math.cos(ph)) * m;
        arm.rotation.x = -hip.rotation.x * 0.8 + 0.07;
      }
    },
  };
}
function makeOrbit(parent, c) {
  const root = group(parent),
    body = group(root, 0, 0.727, 0);
  cyl(body, c.ink, 0, 0, 0, 0.486, 0.159, "y", 0.448, 24);
  cyl(body, c.teal, 0, 0.095, 0, 0.432, 0.12, "y", 0.381, 24);
  cyl(body, c.brass, 0, 0.165, 0, 0.35, 0.033, "y", 0.35, 24);
  const ring = group(body, 0, 0.803, 0);
  hoop(ring, c.brass, 0, 0, 0, 0.602, 0.068);
  hoop(ring, c.teal, 0, 0, 0.012, 0.529, 0.015);
  const core = group(ring);
  cyl(core, c.brass, 0, 0, 0, 0.066, 1.33, "x");
  orb(core, c.glass, 0, 0, 0, 0.364);
  for (const s of [-1, 1]) {
    cyl(ring, c.teal, s * 0.618, 0, 0, 0.124, 0.18, "x");
    cyl(ring, c.brass, s * 0.714, 0, 0, 0.082, 0.034, "x");
    hoop(core, c.teal, 0, 0, s * 0.25, 0.269, 0.028);
    hoop(core, c.light, 0, 0, s * 0.301, 0.201, 0.017);
    orb(core, c.white, -0.086, 0.103, s * 0.341, 0.053);
  }
  const legs = [];
  for (const s of [-1, 1])
    for (const i of [-1, 0, 1]) {
      const leg = group(root, s * 0.304, 0.731, i * 0.275);
      const knee = [s * (i ? 0.382 : 0.529), -0.127, i * 0.327],
        foot = [s * (i ? 0.535 : 0.734), -0.674, i * 0.433];
      orb(leg, c.ink, 0, 0, 0, 0.136);
      strut(leg, c.teal, [0, 0, 0], knee, 0.117, 0.084);
      orb(leg, c.brass, ...knee, 0.103);
      strut(leg, c.ink, knee, foot, 0.086, 0.051);
      strut(
        leg,
        c.teal,
        [knee[0], knee[1] - 0.017, knee[2]],
        V(...knee)
          .lerp(V(...foot), 0.51)
          .toArray(),
        0.102,
        0.079,
      );
      strut(
        leg,
        c.brass,
        [knee[0] + s * 0.052, knee[1] - 0.148, knee[2]],
        foot,
        0.037,
      );
      cyl(leg, c.brass, ...foot, 0.074, 0.119);
      cyl(
        leg,
        c.sole,
        foot[0],
        foot[1] - 0.021,
        foot[2],
        0.112,
        0.066,
        "y",
        0.087,
      );
      legs.push({ leg, phase: (i === 0) === s > 0 ? Math.PI : 0 });
    }
  return {
    root,
    headHeight: 2.224,
    pose(t, dist, speed) {
      ring.rotation.y = 0.54 * Math.sin(t * 0.91);
      core.rotation.x = 0.43 * Math.sin(t * 1.45);
      body.position.y = 0.733 + 0.019 * Math.sin(3 * t);
      for (const { leg, phase } of legs) {
        const a = (dist * TAU) / 0.92 + phase;
        leg.rotation.x = 0.237 * Math.sin(a) * Math.min(1, speed);
        leg.position.y =
          0.731 + 0.098 * Math.max(0, Math.cos(a)) * Math.min(1, speed);
      }
    },
  };
}
export const IDENTITIES = {
  terra: ["T1", "Fox", makeFox],
  deepseek: ["D1", "Snowcat", makeSnowcat],
  qwen: ["Q3", "Atlas", makeAtlas],
  sp_lense: ["S3", "Orbit", makeOrbit],
};
export function robot(id, parent) {
  const bot = IDENTITIES[id][2](parent, paints());
  bot.root.name = IDENTITIES[id][1];
  bot.pose(0, 0, 0);
  return bot;
}
export function makeAgents(parent, rigs = {}) {
  const root = group(parent),
    models = {},
    animations = {};
  for (const id of Object.keys(IDENTITIES)) {
    const rig = rigs[id] ? rigs[id](root) : robot(id, root);
    models[id] = rig.root;
    animations[id] = rig;
    rig.root.visible = id === "terra";
  }
  return { root, models, animations, active: "terra" };
}
