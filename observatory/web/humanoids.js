// Articulated field robots for the Arctic Relay spectator. Metres, Y up, +Z forward.
import * as T from "three";
import { batchBuilding } from "./building-kit.js";

const P = Math.PI,
  TAU = P * 2,
  V = (...a) => new T.Vector3(...a),
  sides = [-1, 1];
function add(p, o, x = 0, y = 0, z = 0) {
  p.add(o);
  o.position.set(x, y, z);
  return o;
}
const group = (p, ...v) => add(p, new T.Group(), ...v);
function mesh(p, m, g, ...v) {
  const a = add(p, new T.Mesh(g, m), ...v);
  a.receiveShadow = a.castShadow = true;
  return a;
}
function cyl(p, m, x, y, z, r, h, axis = "y", top = r, n = 24) {
  const o = mesh(p, m, new T.CylinderGeometry(top, r, h, n), x, y, z);
  if (axis === "x") o.rotation.z = -P / 2;
  if (axis === "z") o.rotation.x = P / 2;
  return o;
}
function oval(p, m, x, y, z, w, h, d) {
  const o = mesh(p, m, new T.SphereGeometry(1, 28, 20), x, y, z);
  o.scale.set(w / 2, h / 2, d / 2);
  return o;
}
function rod(p, m, a, b, r, end = r) {
  const A = V(...a),
    B = V(...b),
    delta = B.clone().sub(A),
    c = A.lerp(B, 0.5);
  const o = cyl(p, m, c.x, c.y, c.z, r, delta.length(), "y", end, 12);
  o.quaternion.setFromUnitVectors(V(0, 1, 0), delta.normalize());
  return o;
}
function hose(p, m, points, r) {
  const path = new T.CatmullRomCurve3(points.map((v) => V(...v)));
  return mesh(p, m, new T.TubeGeometry(path, Math.max(12, points.length * 4), r, 8, false));
}
// Smooth superellipse sections retain crisp reveals between the composite panels.
function shell(p, m, sections, k = 0.68, n = 40) {
  const power = (t) => Math.sign(t) * Math.pow(Math.abs(t), k);
  const vertices = [],
    index = [];
  for (const [y, w, d, z = 0, x = 0] of sections) {
    const base = vertices.length / 3;
    for (let i = 0; i < n; i++) {
      const a = (TAU * i) / n;
      vertices.push(x + w * 0.5 * power(Math.cos(a)), y, z + d * 0.5 * power(Math.sin(a)));
    }
    if (base)
      for (let i = 0; i < n; i++) {
        const a = base + i,
          b = base + ((i + 1) % n);
        index.push(a - n, a, b, b, b - n, a - n);
      }
  }
  const end = vertices.length / 3 - n;
  for (let i = 1; i < n - 1; i++) index.push(0, i, i + 1, end, end + i + 1, end + i);
  const g = new T.BufferGeometry();
  g.setAttribute("position", new T.Float32BufferAttribute(vertices, 3));
  g.setIndex(index);
  g.computeVertexNormals();
  return mesh(p, m, g);
}
function panel(p, m, x, y, z, w, h, d, r = 0.008) {
  const s = Math.min(w / 4, h / 3, d / 4, r),
    y0 = -h / 2,
    y1 = h / 2;
  const a = shell(
    p,
    m,
    [
      [y0, w - 2 * s, d - 2 * s],
      [y0 + s * 0.33, w - s * 0.38, d - s * 0.38],
      [y0 + s, w, d],
      [y1 - s, w, d],
      [y1 - s * 0.33, w - s * 0.38, d - s * 0.38],
      [y1, w - 2 * s, d - 2 * s],
    ],
    0.29,
    20,
  );
  a.position.set(x, y, z);
  return a;
}
function metal(color, metalness = 0.35, roughness = 0.34) {
  return new T.MeshStandardMaterial({ color, metalness, roughness });
}
function paints(teal) {
  const accent = teal ? 0x00afb8 : 0xf29c0d;
  const signal = teal ? 0x40edfa : 0xffba4d;
  const frame = metal(0x344251, 0.51, 0.34),
    silver = metal(0xbdc9cf, 0.63, 0.24);
  return {
    paint: teal ? metal(0x344450, 0.4, 0.3) : metal(0xe0e4e3, 0.14, 0.28),
    accent: metal(accent, 0.24, 0.31),
    glass: metal(0x081722, 0.52, 0.105),
    tint: metal(0x0a3841, 0.52, 0.126),
    silver,
    trim: metal(0x78858b, 0.69, 0.32),
    frame,
    dark: metal(0x182128, 0.19, 0.45),
    rubber: metal(0x161c20, 0.03, 0.8),
    glow: new T.MeshStandardMaterial({
      color: signal,
      emissive: signal,
      emissiveIntensity: 1.1,
      roughness: 0.25,
    }),
    led: new T.MeshStandardMaterial({
      color: 0xc8f6ff,
      emissive: 0xcef5ff,
      emissiveIntensity: 1.35,
    }),
  };
}
function optic(p, c, x, y, z, r, large = false) {
  const a = group(p, x, y, z);
  cyl(a, c.dark, 0, 0, 0, r, r * 0.37, "z", r * 0.97);
  cyl(a, c.trim, 0, 0, r * 0.196, r * 0.89, r * 0.11, "z");
  cyl(a, c.dark, 0, 0, r * 0.264, r * 0.805, r * 0.069, "z");
  cyl(a, large ? c.accent : c.frame, 0, 0, r * 0.312, r * 0.65, r * 0.036, "z");
  oval(a, c.tint, 0, 0, r * 0.336, r * 1.175, r * 1.175, r * 0.5);
  oval(a, c.glass, 0, 0, r * 0.525, r * 0.68, r * 0.68, r * 0.165);
  oval(a, c.led, -r * 0.15, r * 0.18, r * 0.58, r * 0.129, r * 0.129, r * 0.05);
}
function screw(p, c, x, y, z, r = 0.005) {
  cyl(p, c.trim, x, y, z, r, 0.003, "z", r, 12);
  cyl(p, c.dark, x, y, z + 0.0016, r * 0.47, 0.001, "z", r * 0.47, 6);
}
function drive(p, c, x, y, z, s, r, axis = "x", accent = false) {
  const hub = group(p, x, y, z);
  if (axis === "x") hub.rotation.y = (s * P) / 2;
  for (const [mat, d, w, h] of [
    [c.dark, 0, 1, 0.39],
    [c.trim, 0.213, 0.863, 0.06],
    [c.frame, 0.251, 0.782, 0.045],
    [accent ? c.accent : c.silver, 0.289, 0.56, 0.05],
    [c.dark, 0.318, 0.413, 0.022],
    [c.trim, 0.337, 0.24, 0.019],
  ]) {
    cyl(hub, mat, 0, 0, r * d, r * w, r * h, "z");
  }
  for (let i = 0; i < 6; i++)
    cyl(
      hub,
      c.silver,
      r * 0.68 * Math.cos((TAU * i) / 6),
      r * 0.68 * Math.sin((TAU * i) / 6),
      0.278 * r,
      r * 0.055,
      0.004,
      "z",
      r * 0.055,
      6,
    );
}
function fan(p, c, x, y, z, w, h, n = 6) {
  panel(p, c.dark, x, y, z, w, h, 0.009);
  for (let i = 0; i < n; i++)
    panel(
      p,
      c.frame,
      x,
      y + ((i - (n - 1) / 2) * h) / (n + 0.5),
      z + 0.006,
      w * 0.91,
      h / (n * 2.1),
      0.006,
      0.001,
    ).rotation.x = -0.25;
}
function skull(parent, c, teal) {
  const head = group(parent, 0, 0.697, 0.01);
  cyl(head, c.rubber, 0, 0.005, 0, 0.066, 0.126);
  for (let i = 0; i < 4; i++) cyl(head, c.frame, 0, 0.002 + i * 0.013, 0, 0.072, 0.008);
  {
    shell(
      head,
      c.dark,
      [
        [0.03, 0.106, 0.105, 0.036],
        [0.053, 0.155, 0.173, 0.03],
        [0.122, 0.213, 0.243],
        [0.223, 0.218, 0.233, -0.014],
        [0.26, 0.152, 0.202, -0.017],
      ],
      0.85,
    );
    shell(
      head,
      c.paint,
      [
        [0.085, 0.205, 0.141, -0.053],
        [0.116, 0.234, 0.191, -0.045],
        [0.212, 0.246, 0.236, -0.019],
        [0.265, 0.225, 0.222, -0.016],
        [0.301, 0.152, 0.162, -0.013],
        [0.314, 0.073, 0.08, -0.009],
        [0.316, 0.018, 0.02],
      ],
      0.9,
    );
    shell(
      head,
      c.glass,
      [
        [0.066, 0.125, 0.11, 0.084],
        [0.087, 0.168, 0.165, 0.064],
        [0.137, 0.219, 0.216, 0.039],
        [0.19, 0.23, 0.217, 0.032],
        [0.23, 0.207, 0.167, 0.047],
        [0.248, 0.158, 0.122, 0.051],
        [0.253, 0.11, 0.092, 0.05],
      ],
      0.74,
    );
    if (teal) {
      shell(
        head,
        c.frame,
        [
          [0.038, 0.107, 0.08, 0.075],
          [0.075, 0.164, 0.103, 0.102],
          [0.117, 0.188, 0.091, 0.106],
          [0.129, 0.177, 0.054, 0.117],
        ],
        0.46,
      );
      for (const s of sides) {
        panel(head, c.accent, s * 0.107, 0.158, 0.053, 0.021, 0.13, 0.1).rotation.x = 0.22;
        panel(head, c.glow, s * 0.044, 0.175, 0.148, 0.073, 0.006, 0.007, 0.002).rotation.set(
          0,
          s * 0.186,
          s * 0.053,
        );
      }
      fan(head, c, 0, 0.087, 0.157, 0.079, 0.037, 3);
    } else {
      panel(head, c.frame, 0, 0.164, 0.146, 0.127, 0.022, 0.008);
      for (const s of sides) optic(head, c, s * 0.049, 0.164, 0.151, 0.012);
      panel(head, c.glow, 0, 0.164, 0.151, 0.018, 0.004, 0.004);
      shell(
        head,
        c.paint,
        [
          [0.037, 0.115, 0.095, 0.065],
          [0.056, 0.155, 0.126, 0.065],
          [0.078, 0.173, 0.104, 0.085],
          [0.092, 0.17, 0.064, 0.103],
        ],
        0.85,
      );
    }
    for (const s of sides) {
      cyl(head, c.dark, s * 0.113, 0.158, -0.003, 0.067, 0.032, "x");
      cyl(head, c.accent, s * 0.133, 0.158, -0.003, 0.059, 0.012, "x");
      cyl(head, c.paint, s * 0.141, 0.158, -0.003, 0.049, 0.01, "x");
      cyl(head, c.trim, s * 0.147, 0.158, -0.003, 0.01, 0.006, "x");
      hose(
        head,
        c.accent,
        [
          [s * 0.092, 0.236, 0.081],
          [s * 0.089, 0.269, 0.031],
          [s * 0.077, 0.284, -0.063],
          [s * 0.065, 0.244, -0.104],
        ],
        0.005,
      );
    }
  }
  return head;
}
function torso(body, c, teal) {
  const w = teal ? 0.59 : 0.49;
  shell(
    body,
    c.frame,
    [
      [-0.054, 0.236, 0.209],
      [0.024, 0.335, 0.244],
      [0.096, 0.316, 0.214],
      [0.152, 0.235, 0.183],
    ],
    0.65,
  );
  panel(body, c.paint, 0, 0.083, 0.106, 0.209, 0.086, 0.073, 0.015);
  panel(body, c.dark, 0, 0.089, 0.155, 0.082, 0.022, 0.016);
  for (let i = 0; i < 6; i++) {
    const r = 0.136 - 0.018 * Math.sin((P * i) / 5);
    cyl(
      body,
      i % 2 ? c.frame : c.rubber,
      0,
      0.127 + 0.037 * i,
      0,
      r,
      0.035,
      "y",
      r * 0.97,
    ).scale.z = 0.822;
  }
  for (const s of sides) {
    panel(body, c.accent, s * 0.134, 0.079, 0.074, 0.053, 0.067, 0.081).rotation.z = -s * 0.28;
    rod(body, c.trim, [s * 0.081, 0.131, 0.074], [s * 0.151, 0.396, 0.091], 0.019);
    rod(body, c.dark, [s * 0.081, 0.131, 0.074], [s * 0.124, 0.279, 0.083], 0.029, 0.025);
    for (let j = 0; j < 3; j++)
      hose(
        body,
        j === 0 ? c.accent : c.dark,
        [
          [s * (0.111 + 0.016 * j), 0.134, -0.054],
          [s * (0.137 + 0.016 * j), 0.248, -0.067],
          [s * (0.152 + 0.016 * j), 0.386, -0.116],
        ],
        0.009,
      );
  }
  shell(
    body,
    c.dark,
    [
      [0.283, 0.287, 0.23],
      [0.376, w * 0.86, 0.292],
      [0.559, w, 0.277],
      [0.619, w * 0.76, 0.225],
      [0.657, 0.198, 0.187],
    ],
    0.67,
  );
  shell(
    body,
    c.paint,
    [
      [0.33, teal ? 0.36 : w * 0.68, 0.256, 0.01],
      [0.357, teal ? 0.42 : w * 0.774, 0.303, 0.01],
      [0.485, w, teal ? 0.38 : 0.355, 0.016],
      [0.565, w, teal ? 0.35 : 0.326, 0.003],
      [0.605, w * 0.901, 0.289, -0.002],
      [0.669, w * 0.514, 0.22, -0.005],
    ],
    0.67,
  );
  cyl(body, c.frame, 0, 0.66, 0, 0.115, 0.037);
  if (teal) {
    for (const s of sides) {
      const plate = group(body, s * w * 0.226, 0.49, 0.174);
      plate.rotation.y = s * 0.342;
      plate.rotation.z = s * 0.13;
      shell(
        plate,
        c.accent,
        [
          [-0.082, 0.14, 0.06],
          [-0.048, w * 0.37, 0.106],
          [0.015, w * 0.427, 0.126],
          [0.071, w * 0.442, 0.11],
          [0.121, 0.17, 0.073],
        ],
        0.44,
      );
      panel(plate, c.dark, 0, -0.014, 0.062, 0.147, 0.016, 0.007);
      panel(plate, c.glow, 0, -0.014, 0.066, 0.105, 0.005, 0.005, 0.001);
    }
    drive(body, c, 0, 0.497, 0.251, 1, 0.066, "z", true);
    fan(body, c, 0, 0.367, 0.17, 0.134, 0.06, 3);
  } else {
    const medallion = group(body, 0, 0.478, 0.181);
    medallion.rotation.x = -0.12;
    panel(medallion, c.frame, 0, 0, 0, 0.237, 0.059, 0.052, 0.012);
    for (const s of sides) optic(medallion, c, s * 0.083, 0, 0.028, 0.018);
    panel(medallion, c.glow, 0, 0, 0.029, 0.087, 0.006, 0.005);
    for (const s of sides) screw(body, c, s * 0.088, 0.406, 0.177);
  }
  panel(body, c.frame, 0, 0.431, -0.173, w * 0.63, 0.415, 0.168, 0.04);
  panel(body, c.paint, 0, 0.461, -0.268, w * 0.565, 0.332, 0.07, 0.025);
  for (let j = 0; j < 4; j++)
    panel(body, c.dark, 0, 0.48 + j * 0.024, -0.304, w * 0.42, 0.012, 0.008);
  for (const s of sides) {
    panel(body, c.accent, s * w * 0.186, 0.473, -0.306, 0.034, 0.272, 0.017);
    panel(body, c.glow, s * w * 0.176, 0.35, -0.304, 0.039, 0.009, 0.009);
  }
  return w;
}
function hand(p, c, s) {
  const palm = group(p, 0, -0.301, 0);
  cyl(palm, c.trim, 0, 0, 0, 0.047, 0.061);
  cyl(palm, c.rubber, 0, -0.033, 0, 0.05, 0.028);
  panel(palm, c.frame, 0, -0.084, 0, 0.075, 0.114, 0.109, 0.017);
  panel(palm, c.paint, s * 0.033, -0.078, 0.004, 0.023, 0.092, 0.09);
  for (let j = 0; j < 4; j++) {
    const z = -0.043 + j * 0.029,
      len = [0.077, 0.094, 0.106, 0.096][j];
    const joint = group(palm, 0, -0.131, z);
    joint.rotation.z = -s * (0.18 + 0.023 * j);
    cyl(joint, c.trim, 0, 0, 0, 0.014, 0.022, "z", 0.014, 12);
    panel(joint, c.dark, 0, -len * 0.26, 0, 0.025, len * 0.52, 0.021, 0.005);
    cyl(joint, c.trim, 0, -len * 0.51, 0, 0.012, 0.021, "z", 0.012, 10);
    const tip = group(joint, 0, -len * 0.51, 0);
    tip.rotation.z = -s * 0.55;
    panel(tip, c.rubber, 0, -len * 0.245, 0, 0.022, len * 0.51, 0.021, 0.005);
    panel(joint, c.silver, s * 0.012, -len * 0.271, 0, 0.004, len * 0.273, 0.017, 0.001);
  }
  rod(palm, c.frame, [0, -0.074, 0.033], [-s * 0.043, -0.106, 0.073], 0.026, 0.023);
  rod(palm, c.dark, [-s * 0.043, -0.106, 0.073], [-s * 0.067, -0.164, 0.063], 0.019, 0.016);
}
function arm(body, c, s, w, teal) {
  const ax = w / 2 + (teal ? 0.097 : 0.088);
  const shoulder = group(body, s * ax, 0.547, 0);
  oval(shoulder, c.dark, 0, 0, 0, 0.219, 0.195, 0.22);
  cyl(shoulder, c.trim, -s * 0.086, 0, 0, 0.078, 0.144, "x");
  {
    const pad = group(shoulder);
    if (teal) pad.scale.set(1.13, 1.08, 1.14);
    shell(
      pad,
      c.paint,
      [
        [-0.096, 0.204, 0.209, 0, s * 0.027],
        [-0.061, 0.234, 0.245],
        [0.058, 0.223, 0.249],
        [0.117, 0.162, 0.196],
        [0.133, 0.084, 0.108],
      ],
      0.85,
    );
    drive(pad, c, s * 0.118, 0.005, 0, s, 0.068, "x", true);
    panel(pad, c.accent, 0, 0.013, 0.124, 0.112, 0.032, 0.009);
    panel(pad, c.accent, 0, 0.013, -0.124, 0.112, 0.032, 0.009);
    for (const a of sides) screw(pad, c, 0.043 * a, -0.036, 0.121);
  }
  cyl(shoulder, c.frame, 0, -0.216, 0, 0.058, 0.267);
  {
    // Keep both hinge locations fixed while the upper arm tapers into the elbow.
    const profile = teal
      ? [
          [-0.285, 0.109, 0.11],
          [-0.264, 0.139, 0.144],
          [-0.211, 0.176, 0.186, 0.013],
          [-0.164, 0.178, 0.197, 0.009],
          [-0.118, 0.154, 0.159],
        ]
      : [
          [-0.285, 0.107, 0.104],
          [-0.264, 0.131, 0.136],
          [-0.167, 0.15, 0.163],
          [-0.128, 0.136, 0.148],
        ];
    shell(shoulder, c.paint, profile, 0.71);
    cyl(shoulder, c.frame, 0, -0.268, 0, 0.071, 0.02);
  }
  rod(shoulder, c.silver, [s * 0.051, -0.092, -0.043], [s * 0.052, -0.317, -0.044], 0.013);
  hose(
    shoulder,
    c.rubber,
    [
      [0, -0.094, -0.075],
      [s * 0.027, -0.184, -0.087],
      [s * 0.021, -0.353, -0.074],
      [0, -0.378, 0.018],
    ],
    0.013,
  );
  const elbow = group(shoulder, 0, -0.332, 0);
  cyl(elbow, c.dark, 0, 0, 0, 0.074, 0.139, "x");
  drive(elbow, c, s * 0.067, 0, 0, s, 0.064);
  rod(elbow, c.frame, [0, -0.017, 0], [0, -0.306, 0], 0.052, 0.041);
  const sleeve = group(elbow);
  if (teal) sleeve.scale.set(1.095, 1, 1.1);
  shell(
    sleeve,
    c.paint,
    [
      [-0.275, 0.093, 0.101],
      [-0.246, 0.133, 0.137],
      [-0.133, 0.164, 0.182],
      [-0.078, 0.155, 0.152],
      [-0.067, 0.11, 0.119],
    ],
    0.77,
  );
  panel(sleeve, c.frame, s * 0.078, -0.143, 0, 0.009, 0.099, 0.069);
  panel(sleeve, c.glow, s * 0.084, -0.141, 0, 0.006, 0.058, 0.009, 0.001);
  cyl(sleeve, c.frame, 0, -0.255, 0, 0.069, 0.016);
  hand(elbow, c, s);
  return { shoulder, elbow };
}
function leg(root, c, teal, s) {
  const hip = group(root, s * 0.112, 1, 0);
  cyl(hip, c.dark, 0, 0, 0, 0.102, 0.159, "x");
  drive(hip, c, s * 0.081, 0, 0, s, 0.086, "x", true);
  rod(hip, c.frame, [0, -0.04, 0], [0, -0.428, 0], 0.081, 0.052);
  for (const j of sides) {
    rod(hip, c.silver, [j * 0.049, -0.096, -0.054], [j * 0.049, -0.373, -0.059], 0.018);
    rod(hip, c.dark, [j * 0.049, -0.103, -0.054], [j * 0.049, -0.256, -0.055], 0.025);
  }
  {
    shell(
      hip,
      c.paint,
      [
        [-0.365, 0.125, 0.13, 0.018],
        [-0.337, 0.159, 0.174, 0.018],
        [-0.223, 0.186, 0.213, 0.02],
        [-0.13, 0.18, 0.198, 0.016],
        [-0.106, 0.143, 0.152],
      ],
      0.644,
    );
    panel(hip, c.accent, s * 0.082, -0.204, 0.042, 0.025, 0.135, 0.067).rotation.z = -s * 0.045;
    panel(hip, c.frame, 0, -0.308, 0.113, 0.083, 0.009, 0.008);
  }
  const knee = group(hip, 0, -0.425, 0);
  cyl(knee, c.frame, 0, 0, 0, 0.092, 0.162, "x");
  drive(knee, c, s * 0.083, 0, 0, s, 0.085, "x", true);
  panel(knee, c.paint, 0, 0, 0.077, 0.148, 0.147, 0.078, 0.021).rotation.x = 0.094;
  panel(knee, c.accent, 0, 0.021, 0.118, 0.08, 0.012, 0.004);
  rod(knee, c.frame, [0, -0.061, 0], [0, -0.424, 0], 0.05, 0.035);
  for (const j of sides) {
    rod(knee, c.silver, [j * 0.043, -0.111, -0.082], [j * 0.043, -0.401, -0.035], 0.015);
    rod(knee, c.dark, [j * 0.043, -0.109, -0.082], [j * 0.043, -0.262, -0.056], 0.023);
  }
  const shin = group(knee);
  shell(
    shin,
    teal ? c.accent : c.paint,
    [
      [-0.366, 0.092, 0.118, 0.023],
      [-0.35, 0.13, 0.143, 0.027],
      [-0.168, 0.161, 0.186, 0.022],
      [-0.118, 0.16, 0.189, 0.013],
      [-0.095, 0.138, 0.175, 0.018],
    ],
    0.56,
  );
  if (teal) fan(shin, c, 0, -0.187, 0.116, 0.076, 0.08, 5);
  panel(shin, c.dark, s * 0.073, -0.217, 0, 0.019, 0.154, 0.06);
  panel(shin, c.accent, s * 0.083, -0.214, 0, 0.012, 0.083, 0.027);
  cyl(shin, c.frame, 0, -0.357, 0.017, 0.072, 0.022);
  const foot = group(knee, 0, -0.425, 0);
  cyl(foot, c.rubber, 0, 0, 0, 0.059, 0.124, "x");
  drive(foot, c, s * 0.061, 0, 0, s, 0.049);
  panel(foot, c.rubber, 0, -0.094, 0.043, 0.178, 0.044, 0.323, 0.015);
  for (let j = 0; j < 7; j++)
    panel(foot, c.dark, 0, -0.116, j * 0.044 - 0.086, 0.169, 0.013, 0.036);
  shell(
    foot,
    c.frame,
    [
      [-0.08, 0.177, 0.316, 0.044],
      [-0.049, 0.178, 0.301, 0.046],
      [-0.013, 0.155, 0.238, 0.021],
      [0.005, 0.132, 0.14, 0],
    ],
    0.5,
  );
  panel(foot, c.paint, 0, -0.044, 0.131, 0.171, 0.057, 0.132, 0.019).rotation.x = 0.104;
  return { s, hip, knee, foot };
}

// A small sky reflection for curved visors and brushed metal. Keep the island
// lighting intact and share this map between all the panels on one character.
function skyReflection() {
  const w = 256,
    h = 128;
  const data = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    const v = y / h;
    for (let x = 0; x < w; x++) {
      const u = x / w;
      const window =
        v > 0.45 &&
        v < 0.78 &&
        (Math.abs(u - 0.15) < 0.022 || Math.abs(u - 0.42) < 0.012 || Math.abs(u - 0.85) < 0.05);
      const sky = window ? 1 : v < 0.45 ? 0.14 : v < 0.51 ? 0.035 : 0.78 - 0.95 * (v - 0.51);
      const q = (y * w + x) * 4;
      data[q] = 207 * sky;
      data[q + 1] = 232 * sky;
      data[q + 2] = 255 * sky;
      data[q + 3] = 255;
    }
  }
  const texture = new T.DataTexture(data, w, h);
  texture.mapping = T.EquirectangularReflectionMapping;
  texture.needsUpdate = true;
  return texture;
}

// Character choice affects only the spectator view.
export function humanoid(teal, parent) {
  const c = paints(teal),
    root = group(parent),
    body = group(root, 0, 0.968, 0);
  const reflection = skyReflection();
  for (const mat of Object.values(c)) {
    if (mat.metalness > 0.1) {
      mat.envMap = reflection;
      mat.envMapIntensity = mat === c.glass ? 0.44 : 0.51;
    }
  }
  const w = torso(body, c, teal),
    head = skull(body, c, teal);
  const limbs = sides.map((s) => ({ ...leg(root, c, teal, s), ...arm(body, c, s, w, teal) }));
  root.name = teal ? "Strata" : "Alpine";
  // Batch just the rigid pieces. Keep every animated hinge independent.
  const parts = [
    body,
    head,
    ...limbs.flatMap((l) => [l.hip, l.knee, l.foot, l.shoulder, l.elbow]),
  ];
  for (const a of parts) {
    const joints = a.children.filter((node) => parts.includes(node));
    for (const j of joints) a.remove(j);
    batchBuilding(a);
    for (const j of joints) a.add(j);
  }
  const rig = {
    root,
    headHeight: 2.01,
    pose(t, meters, speed) {
      const m = Math.min(1, speed * 1.3),
        phase = (meters * TAU) / 1.24;
      const y = 0.824 - 0.052 * m * Math.sin(phase) ** 2 + 0.001 * Math.sin(t * 1.76);
      body.position.y = y + 0.123;
      body.rotation.y = 0.116 * m * Math.sin(phase);
      body.rotation.z = 0.022 * m * Math.cos(phase);
      body.rotation.x = 0.021 + 0.06 * m;
      head.rotation.y = 0.176 * Math.sin(1.24 * t) * (1 - m) - body.rotation.y * 0.7;
      head.rotation.x = -0.048 + 0.047 * Math.cos(t * 1.43) - body.rotation.x * 0.48;
      for (const { s, hip, knee, foot, shoulder, elbow } of limbs) {
        const a = phase + (s === 1 ? 0 : P);
        // Constant-speed planted foot over the stance half of a stride.
        const swing = Math.cos(a) > 0;
        const stride = swing ? Math.sin(a) : (Math.asin(Math.sin(a)) * 2) / P;
        const x = 0.31 * m * stride - 0.012 * (1 - m);
        const h = y - 0.118 * m * Math.max(0, Math.cos(a)) ** 1.5;
        const bend = Math.acos(Math.min(0.999, Math.hypot(x, h) / 0.85));
        hip.position.y = y + 0.123;
        hip.rotation.x = -Math.atan2(x, h) - bend;
        knee.rotation.x = bend * 2;
        foot.rotation.x =
          -knee.rotation.x - hip.rotation.x + 0.17 * m * Math.max(0, Math.cos(a)) ** 2;
        shoulder.rotation.x = 0.096 + 0.421 * m * Math.sin(a);
        shoulder.rotation.z = s * (0.105 + 0.021 * m * Math.cos(a));
        elbow.rotation.x = -0.32 - 0.207 * m - 0.041 * Math.sin(t * 1.52 + s);
      }
    },
  };
  rig.pose(0, 0, 0);
  return rig;
}
