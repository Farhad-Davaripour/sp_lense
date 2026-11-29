import * as THREE from "three";

// Group origins are at ground level. The four facilities intentionally share
// no repeated building shell: their roofs and mechanical equipment identify
// them even when their front signs face away from the camera.
function snowLedge(group, kit, width, depth, y) {
  const snow = kit.mat(0xdce9ed, { roughness: 0.95 });
  for (const z of [-depth / 2, depth / 2])
    kit.box(group, [width, 0.025, 0.065], [0, y, z], snow);
  for (const x of [-width / 2, width / 2])
    kit.box(group, [0.065, 0.025, depth], [x, y, 0], snow);
}

function window(group, kit, x, y, z, width, height, glass, frame) {
  kit.box(group, [width + 0.06, height + 0.06, 0.035], [x, y, z], frame);
  kit.box(group, [width, height, 0.039], [x, y, z + 0.023], glass);
}

function roofPanel(group, width, depth, x, y, angle, mat) {
  const panel = new THREE.Mesh(new THREE.BoxGeometry(width, 0.075, depth), mat);
  panel.position.set(x, y, 0);
  panel.rotation.z = angle;
  panel.castShadow = true;
  panel.receiveShadow = true;
  group.add(panel);
}

function gableGlass(group, z, glass) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute(
    "position",
    new THREE.Float32BufferAttribute(
      [-0.49, 0.7, z, 0.49, 0.7, z, 0, 1.16, z],
      3,
    ),
  );
  geometry.computeVertexNormals();
  const pane = new THREE.Mesh(geometry, glass);
  pane.castShadow = false;
  group.add(pane);
}

function north(group, kit) {
  const concrete = kit.finish("concrete", 0x84949b);
  const graphite = kit.finish("metal", 0x344852);
  const deep = kit.mat(0x1d333e, { metalness: 0.32, roughness: 0.56 });
  const aqua = kit.mat(0x427981, {
    emissive: 0x3b9da9,
    emissiveIntensity: 0.2,
    roughness: 0.37,
  });
  const rim = kit.finish("metal", 0x617981);
  const roof = kit.finish("roof", 0xa7b9be);
  kit.box(group, [3.65, 0.14, 2.25], [0, 0.07, 0], concrete);
  // Split the machine hall and lower mechanical wing across two roof levels.
  kit.box(group, [3.47, 1.24, 1.49], [0, 0.77, 0.27], graphite);
  kit.box(group, [3.26, 0.81, 0.58], [-0.04, 0.555, -0.737], deep);
  kit.box(group, [3.36, 0.08, 0.68], [-0.04, 1.01, -0.737], roof);
  kit.box(group, [3.58, 0.1, 1.62], [0, 1.44, 0.27], roof);
  kit.box(group, [3.53, 0.023, 0.075], [0, 1.503, 0.99], kit.mat(0xe3ebed));
  // Galvanized headers feed four brightly tagged bypass risers along the end wall.
  const pipe = kit.mat(0xb6c8c8, { metalness: 0.54, roughness: 0.35 });
  for (const y of [0.38, 0.91])
    kit.beam(group, [1.79, y, -0.45], [1.79, y, 0.92], 0.045, pipe, 12);
  for (const z of [-0.3, 0.05, 0.4, 0.75]) {
    kit.beam(group, [1.79, 0.38, z], [1.79, 0.91, z], 0.034, pipe, 10);
    kit.cylinder(group, 0.06, 0.06, 0.07, [1.79, 0.57, z], kit.mat(0xe0954f));
  }
  for (const z of [-0.91, -0.75, -0.59]) {
    kit.box(group, [0.05, 0.4, 0.09], [1.61, 0.66, z], rim);
  }

  // A dark recessed cold aisle is visible through framed blue glazing.
  kit.box(group, [2.76, 0.63, 0.055], [0, 0.79, 1.035], deep);
  for (const x of [-1.17, -0.7, -0.23, 0.24, 0.71, 1.18]) {
    window(group, kit, x, 0.81, 1.074, 0.31, 0.43, aqua, rim);
    // Server sleds and indicator lamps show through the cold-aisle glazing.
    for (const y of [0.66, 0.76, 0.86, 0.96]) {
      kit.box(group, [0.27, 0.032, 0.01], [x, y, 1.121], deep, false);
      kit.box(
        group,
        [0.026, 0.015, 0.012],
        [x - 0.088, y, 1.13],
        kit.mat(0x76c2ae, { emissive: 0x428d7b, emissiveIntensity: 0.5 }),
        false,
      );
    }
    kit.box(group, [0.19, 0.16, 0.035], [x, 0.97, -1.045], deep);
  }
  for (const x of [-1.7, 1.7]) {
    kit.box(group, [0.09, 1.06, 0.12], [x, 0.79, 1.08], rim);
    for (const z of [-0.55, 0.02, 0.58])
      kit.box(
        group,
        [0.05, 0.37, 0.31],
        [x + (x < 0 ? -0.015 : 0.015), 0.85, z],
        deep,
      );
  }
  kit.sign(group, "NORTH / DATA CENTER", [0, 1.25, 1.115], 1.73, 0.19, {
    background: "#1c343d",
    ink: "#d1edf0",
  });

  // Four broad roof fans read as mechanical plant from orbit or follow views.
  for (const x of [-1.2, -0.4, 0.4, 1.2]) {
    kit.cylinder(group, 0.33, 0.33, 0.12, [x, 1.58, 0], deep, 20);
    kit.cylinder(group, 0.27, 0.27, 0.028, [x, 1.66, 0], rim, 20);
    kit.cylinder(group, 0.07, 0.07, 0.035, [x, 1.69, 0], aqua, 12);
    for (let i = 0; i < 6; i++) {
      const a = (i * Math.PI) / 3;
      const blade = kit.box(
        group,
        [0.15, 0.018, 0.065],
        [x + Math.cos(a) * 0.145, 1.68, Math.sin(a) * 0.145],
        deep,
      );
      blade.rotation.y = -a - 0.43;
    }
    kit.beam(group, [x - 0.24, 1.685, 0], [x + 0.24, 1.685, 0], 0.018, deep);
    kit.beam(group, [x, 1.685, -0.24], [x, 1.685, 0.24], 0.018, deep);
  }
  return true;
}

function west(group, kit) {
  const timber = kit.finish("timber", 0x896e59);
  const steel = kit.finish("metal", 0x586b73);
  const roof = kit.finish("roof", 0x58686d);
  const glass = kit.mat(0x8eb7b7, {
    metalness: 0.24,
    roughness: 0.32,
    side: THREE.DoubleSide,
    emissive: 0x315d63,
    emissiveIntensity: 0.24,
  });
  const snow = kit.mat(0xe1e9ea, { roughness: 0.96 });
  kit.box(group, [1.32, 0.1, 1.04], [0, 0.05, 0], steel);
  kit.box(group, [1.2, 0.6, 0.88], [0, 0.4, 0], timber);
  for (const z of [-0.46, 0.46]) {
    gableGlass(group, z, glass);
    kit.beam(group, [-0.59, 0.68, z], [0, 1.2, z], 0.027, steel);
    kit.beam(group, [0, 1.2, z], [0.59, 0.68, z], 0.027, steel);
  }
  roofPanel(group, 0.88, 1.08, -0.32, 0.96, 0.72, roof);
  roofPanel(group, 0.88, 1.08, 0.32, 0.96, -0.72, roof);
  kit.beam(group, [0, 1.23, -0.55], [0, 1.23, 0.55], 0.027, snow);
  for (const x of [-0.48, -0.16, 0.16, 0.48]) {
    kit.box(group, [0.045, 0.48, 0.045], [x, 0.43, 0.455], steel);
    kit.box(group, [0.045, 0.48, 0.045], [x, 0.43, -0.455], steel);
  }
  kit.box(group, [0.28, 0.43, 0.055], [0, 0.32, 0.485], steel);
  const umber = kit.mat(0x5e4839),
    flashing = kit.mat(0xb3c3b8, { metalness: 0.4 });
  for (const side of [-1, 1]) {
    for (const z of [-0.3, 0, 0.3]) {
      kit.box(group, [0.025, 0.29, 0.21], [side * 0.612, 0.46, z], glass);
      kit.box(group, [0.04, 0.035, 0.235], [side * 0.622, 0.44, z], umber);
      kit.box(group, [0.04, 0.035, 0.255], [side * 0.622, 0.29, z], flashing);
    }
    for (const z of [-0.46, -0.14, 0.16, 0.46])
      kit.beam(
        group,
        [side * 0.6, 0.13, z],
        [side * 0.6, 0.72, z],
        0.028,
        umber,
      );
  }
  // Storm porch spans the timber-framed approach to the gable door.
  const awning = kit.box(group, [0.65, 0.048, 0.21], [0, 0.69, 0.48], roof);
  awning.rotation.x = 0.12;
  for (const x of [-0.28, 0.28])
    kit.beam(group, [x, 0.15, 0.55], [x, 0.68, 0.55], 0.024, umber);
  kit.box(group, [0.47, 0.038, 0.15], [0, 0.13, 0.49], flashing);
  kit.beam(group, [0, 0.71, 0.478], [0, 1.12, 0.478], 0.016, umber);
  kit.sign(group, "WEST / CEDAR", [0, 0.57, 0.49], 0.63, 0.12, {
    background: "#43545a",
    ink: "#f3e9d8",
  });
  return true;
}

function east(group, kit) {
  const brick = kit.finish("brick", 0x8b554a);
  const concrete = kit.finish("concrete", 0x97918a);
  const oxide = kit.finish("metal", 0x685453);
  const dark = kit.mat(0x334047, { metalness: 0.24, roughness: 0.59 });
  const amber = kit.mat(0xe6b988, {
    emissive: 0x9d603d,
    emissiveIntensity: 0.32,
    roughness: 0.5,
  });
  kit.box(group, [1.32, 0.11, 1.04], [0, 0.055, 0], concrete);
  kit.box(group, [1.2, 0.88, 0.9], [0, 0.55, 0], brick);
  kit.box(group, [1.3, 0.12, 1.0], [0, 1.04, 0], concrete);
  snowLedge(group, kit, 1.28, 0.98, 1.11);
  kit.box(group, [0.36, 0.63, 0.055], [0, 0.42, 0.48], dark);
  kit.sign(group, "EAST / RECTIFIER", [0, 0.88, 0.51], 0.8, 0.13, {
    background: "#533d3a",
    ink: "#f1ded3",
  });
  for (const x of [-0.38, 0.38]) {
    window(group, kit, x, 0.64, 0.475, 0.16, 0.31, amber, oxide);
    kit.cylinder(
      group,
      0.085,
      0.092,
      x < 0 ? 0.76 : 0.91,
      [x, x < 0 ? 1.47 : 1.54, -0.23],
      oxide,
      12,
    );
    kit.cylinder(
      group,
      0.115,
      0.115,
      0.075,
      [x, x < 0 ? 1.88 : 2.02, -0.23],
      dark,
      12,
    );
  }
  const copper = kit.mat(0xab7756, { metalness: 0.55, roughness: 0.4 }),
    zinc = kit.mat(0xa8b3b4, { metalness: 0.55 });
  for (const x of [-0.38, 0.38]) {
    const top = x < 0 ? 1.88 : 2.02;
    for (const y of [1.23, 1.54, top - 0.08])
      kit.cylinder(group, 0.101, 0.101, 0.03, [x, y, -0.23], zinc);
    kit.beam(group, [x, 1.35, -0.23], [x * 0.34, 1.115, -0.44], 0.012, zinc);
  }
  // The external heat exchanger's folded fins and copper return pipes.
  kit.box(group, [0.1, 0.49, 0.68], [0.604, 0.64, 0], dark);
  for (let i = 0; i < 9; i++)
    kit.box(
      group,
      [0.099, 0.4, 0.027],
      [0.655, 0.64, -0.31 + i * 0.077],
      concrete,
    );
  for (const y of [0.405, 0.875])
    kit.beam(group, [0.68, y, -0.33], [0.68, y, 0.33], 0.026, copper);
  for (const x of [-0.38, 0.38])
    kit.box(group, [0.24, 0.045, 0.07], [x, 0.815, 0.488], concrete);
  kit.box(group, [0.39, 0.045, 0.12], [0, 0.729, 0.48], oxide);
  // Tall narrow radiator banks break up both side elevations.
  for (const side of [-1, 1]) {
    kit.box(group, [0.07, 0.55, 0.7], [side * 0.625, 0.63, 0], dark);
    for (const z of [-0.24, -0.12, 0, 0.12, 0.24])
      kit.box(group, [0.075, 0.48, 0.028], [side * 0.67, 0.64, z], oxide);
  }
  return true;
}

function coastal(group, kit) {
  const marine = kit.finish("metal", 0x39718a);
  const pale = kit.finish("metal", 0xb9cbd2);
  const concrete = kit.finish("concrete", 0x9aaeb4);
  const brace = kit.mat(0x536b73, { metalness: 0.45, roughness: 0.58 });
  const glass = kit.mat(0x91d8de, {
    emissive: 0x2f929f,
    emissiveIntensity: 0.36,
    metalness: 0.25,
    roughness: 0.36,
  });
  for (const x of [-0.47, 0.47]) {
    for (const z of [-0.34, 0.34]) {
      kit.box(group, [0.13, 0.1, 0.13], [x, 0.05, z], concrete);
      kit.beam(group, [x, 0.1, z], [x, 0.63, z], 0.045, brace);
    }
    kit.beam(group, [x, 0.18, -0.34], [x, 0.56, 0.34], 0.025, brace);
    kit.beam(group, [x, 0.56, -0.34], [x, 0.18, 0.34], 0.025, brace);
  }
  for (const z of [-0.34, 0.34])
    kit.beam(group, [-0.47, 0.16, z], [0.47, 0.55, z], 0.025, brace);
  kit.box(group, [1.32, 0.12, 1.04], [0, 0.67, 0], pale);
  kit.box(group, [1.17, 0.58, 0.86], [0, 1.02, 0], marine);
  kit.box(group, [1.29, 0.1, 0.99], [0, 1.36, 0], pale);
  snowLedge(group, kit, 1.27, 0.97, 1.42);
  for (const x of [-0.35, 0.35]) {
    window(group, kit, x, 1.04, 0.445, 0.21, 0.27, glass, brace);
    window(group, kit, x, 1.04, -0.465, 0.21, 0.27, glass, brace);
  }
  kit.sign(group, "COASTAL / LINK", [0, 1.28, 0.52], 0.76, 0.12, {
    background: "#20536d",
    ink: "#eff9f9",
  });
  // The elevated communications housing is reached by a caged service ladder.
  for (const z of [0.145, 0.345])
    kit.beam(group, [0.644, 0.08, z], [0.644, 1.4, z], 0.019, pale);
  for (let i = 0; i < 9; i++)
    kit.beam(
      group,
      [0.644, 0.13 + i * 0.141, 0.145],
      [0.644, 0.13 + i * 0.141, 0.345],
      0.013,
      brace,
    );
  kit.box(group, [0.035, 0.44, 0.26], [0.596, 1.0, 0.245], brace);
  kit.box(group, [0.043, 0.15, 0.16], [0.617, 1.09, 0.245], glass);
  kit.box(group, [0.1, 0.045, 0.3], [0.62, 0.74, 0.245], pale);
  for (const y of [0.88, 1.18])
    kit.beam(group, [-0.58, y, 0.46], [-0.58, y, -0.46], 0.015, pale);
  // The radome sits on a supported mast, clear of the roof's snow ledge.
  kit.beam(group, [0.31, 1.42, -0.22], [0.31, 1.72, -0.22], 0.045, brace);
  kit.cylinder(group, 0.23, 0.23, 0.06, [0.31, 1.75, -0.22], pale, 16);
  const dome = new THREE.Mesh(
    new THREE.SphereGeometry(0.22, 16, 8, 0, Math.PI * 2, 0, Math.PI / 2),
    kit.mat(0xe7eef0, { metalness: 0.12, roughness: 0.75 }),
  );
  dome.position.set(0.31, 1.78, -0.22);
  dome.castShadow = true;
  group.add(dome);
  return true;
}

export function buildDataCenter(id, group, kit) {
  switch (id) {
    case "region_north":
      return north(group, kit);
    case "region_west":
      return west(group, kit);
    case "region_east":
      return east(group, kit);
    case "region_coastal":
      return coastal(group, kit);
    default:
      return false;
  }
}
