import * as THREE from "three";

// Five small, distinct company landmarks. Coordinates are local to each
// existing site center; their foundations stay within a 1.45 x 1.10 pad.
export function buildCompany(id, group, kit) {
  const { box, cylinder, beam, mat, finish, sign } = kit;
  const snow = mat(0xe9efea, { roughness: 0.96 });
  const lamp = mat(0xf6c681, {
    emissive: 0xe99b54,
    emissiveIntensity: 1.55,
  });
  const dark = mat(0x273e48, { roughness: 0.67, metalness: 0.19 });

  function foundation(width = 1.38, depth = 1.04) {
    box(group, [width, 0.1, depth], [0, 0.05, 0], finish("concrete", 0x8b9b9b));
  }

  function frontAndBack(text, y, width, background, ink = "#f4eee1") {
    const backing = mat(background, { roughness: 0.74 });
    for (const z of [-0.508, 0.508])
      box(group, [width + 0.075, 0.19, 0.068], [0, y, z], backing);
    sign(group, text, [0, y, 0.548], width, 0.15, { background, ink });
    sign(group, text, [0, y, -0.548], width, 0.15, {
      background,
      ink,
      yaw: Math.PI,
    });
  }

  function pairedWindows(xs, y, z, width, height, glazing, trim) {
    for (const x of xs) {
      box(group, [width + 0.07, height + 0.07, 0.035], [x, y, z], trim);
      box(
        group,
        [width, height, 0.039],
        [x, y, z + Math.sign(z) * 0.028],
        glazing,
      );
    }
  }

  function sideOpening(x, y, z, depth, height, glazing, trim) {
    box(group, [0.046, height + 0.09, depth + 0.08], [x, y, z], trim);
    box(group, [0.05, height, depth], [x + 0.032, y, z], glazing);
    box(
      group,
      [0.065, 0.035, depth + 0.09],
      [x + 0.02, y + height / 2 + 0.055, z],
      trim,
    );
  }

  if (id === "harbor_press") {
    const brick = finish("brick", 0x773941);
    const cap = finish("roof", 0x3d5359);
    const cream = finish("concrete", 0xc7b9ab);
    const glass = mat(0x8bb3b6, { roughness: 0.26, metalness: 0.19 });
    const glazedRiser = mat(0x6e9fa8, {
      roughness: 0.26,
      metalness: 0.23,
      side: THREE.DoubleSide,
    });
    const pressBrick = finish("brick", 0x652d35);
    foundation(1.42, 1.05);
    box(group, [1.31, 0.87, 0.88], [0, 0.535, 0], brick);
    // Pilasters and a horizontal lintel read on every side, even in a rear view.
    for (const x of [-0.59, 0.59]) {
      for (const z of [-0.445, 0.445])
        box(group, [0.075, 0.88, 0.075], [x, 0.535, z], cream);
    }
    for (const z of [-0.47, 0.47]) {
      pairedWindows([-0.36, 0.36], 0.58, z, 0.19, 0.32, glass, cream);
      box(group, [1.27, 0.06, 0.065], [0, 0.94, z], cream);
      for (const x of [-0.36, 0.36]) {
        box(group, [0.31, 0.07, 0.08], [x, 0.785, z], pressBrick);
        box(
          group,
          [0.026, 0.32, 0.05],
          [x, 0.58, z + Math.sign(z) * 0.052],
          cream,
        );
      }
    }
    // An offset service stair core gives the press hall a second volume.
    box(group, [0.24, 1.03, 0.29], [0.545, 0.615, -0.27], pressBrick);
    box(group, [0.075, 0.48, 0.2], [0.679, 0.4, -0.27], dark);
    box(group, [0.078, 0.09, 0.17], [0.684, 0.8, -0.27], glass);
    sideOpening(0.66, 0.58, 0.19, 0.23, 0.33, glass, cream);
    box(group, [0.073, 0.06, 0.33], [0.682, 0.81, 0.19], pressBrick);
    // Three short industrial sawteeth with bright clerestory faces.
    for (let i = 0; i < 3; i += 1) {
      const x = -0.43 + i * 0.43;
      const slope = box(group, [0.44, 0.06, 0.94], [x, 1.13, 0], cap);
      if (slope?.rotation) slope.rotation.z = -0.31;
      box(group, [0.055, 0.22, 0.91], [x - 0.19, 1.2, 0], glass);
      box(group, [0.055, 0.045, 0.94], [x - 0.19, 1.31, 0], cream);
      box(group, [0.17, 0.025, 0.8], [x + 0.1, 1.19, 0], snow);
      for (const z of [-0.476, 0.476]) {
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute(
          "position",
          new THREE.Float32BufferAttribute(
            [x - 0.21, 1.0, z, x + 0.19, 1.0, z, x - 0.21, 1.27, z],
            3,
          ),
        );
        geometry.computeVertexNormals();
        const pane = new THREE.Mesh(geometry, glazedRiser);
        pane.castShadow = false;
        group.add(pane);
        beam(group, [x - 0.21, 1.0, z], [x - 0.21, 1.27, z], 0.012, cream, 5);
        beam(group, [x - 0.21, 1.27, z], [x + 0.19, 1.0, z], 0.012, cream, 5);
      }
    }
    // Visible side-handling paper rolls, with exposed dark mandrels.
    for (const z of [-0.06, 0.28]) {
      const roll = cylinder(
        group,
        0.115,
        0.115,
        0.19,
        [0.6, 0.22, z],
        cream,
        14,
      );
      if (roll?.rotation) roll.rotation.z = Math.PI / 2;
      const core = cylinder(
        group,
        0.035,
        0.035,
        0.198,
        [0.6, 0.22, z],
        dark,
        10,
      );
      if (core?.rotation) core.rotation.z = Math.PI / 2;
    }
    frontAndBack("HARBOR PRESS", 0.81, 0.91, "#4d222b");
    return true;
  }

  if (id === "meridian_booking") {
    const cobalt = finish("metal", 0x315a89);
    const stone = finish("concrete", 0xd4d9d5);
    const brass = mat(0xc7a565, { metalness: 0.58, roughness: 0.38 });
    const deepGlass = mat(0x648aa4, {
      metalness: 0.27,
      roughness: 0.24,
      emissive: 0x294d65,
      emissiveIntensity: 0.12,
    });
    const glass = new THREE.MeshStandardMaterial({
      color: 0x79b9d3,
      transparent: true,
      opacity: 0.84,
      metalness: 0.18,
      roughness: 0.21,
      side: THREE.DoubleSide,
    });
    foundation(1.38, 1.04);
    box(group, [1.19, 0.76, 0.89], [0, 0.49, 0], cobalt);
    for (const x of [-0.55, 0.55]) {
      box(group, [0.08, 0.91, 0.09], [x, 0.57, 0.445], stone);
      box(group, [0.08, 0.91, 0.09], [x, 0.57, -0.445], stone);
    }
    for (const z of [-0.462, 0.462]) {
      pairedWindows([-0.3, 0.3], 0.55, z, 0.18, 0.37, deepGlass, brass);
      box(group, [1.15, 0.045, 0.06], [0, 0.86, z], brass);
    }
    // Side ticket office and a recessed glazed concourse face the atlas camera.
    box(group, [0.23, 0.83, 0.33], [0.5, 0.52, -0.28], stone);
    box(group, [0.068, 0.44, 0.22], [0.632, 0.56, -0.27], deepGlass);
    sideOpening(0.601, 0.54, 0.18, 0.41, 0.51, deepGlass, brass);
    for (const z of [-0.02, 0.18, 0.38]) {
      box(group, [0.066, 0.54, 0.023], [0.652, 0.54, z], brass);
    }
    box(group, [0.07, 0.035, 0.49], [0.651, 0.55, 0.18], brass);
    // A real half-cylinder vault exposes the same arched silhouette at both ends.
    const vault = new THREE.Mesh(
      new THREE.CylinderGeometry(
        0.57,
        0.57,
        0.91,
        20,
        1,
        false,
        Math.PI / 2,
        Math.PI,
      ),
      glass,
    );
    vault.rotation.x = Math.PI / 2;
    vault.position.y = 0.86;
    vault.castShadow = true;
    group.add(vault);
    for (const z of [-0.42, 0, 0.42]) {
      for (let i = 0; i < 7; i += 1) {
        const a = (Math.PI * i) / 6;
        const b = (Math.PI * (i + 1)) / 6;
        const arch = (theta) => [
          0.57 * Math.cos(theta),
          0.86 + 0.57 * Math.sin(theta),
          z,
        ];
        beam(group, arch(a), arch(b), 0.017, brass, 5);
      }
    }
    for (const z of [-0.475, 0.475]) {
      const face = cylinder(
        group,
        0.125,
        0.125,
        0.033,
        [0, 1.28, z],
        stone,
        18,
      );
      if (face?.rotation) face.rotation.x = Math.PI / 2;
      beam(
        group,
        [0, 1.28, z + Math.sign(z) * 0.026],
        [0.055, 1.32, z + Math.sign(z) * 0.026],
        0.009,
        dark,
        5,
      );
      beam(
        group,
        [0, 1.28, z + Math.sign(z) * 0.026],
        [-0.03, 1.23, z + Math.sign(z) * 0.026],
        0.009,
        dark,
        5,
      );
    }
    // A projecting side clock reads as a terminal landmark from the 3/4 view.
    const sideClock = cylinder(
      group,
      0.18,
      0.18,
      0.06,
      [0.662, 1.16, 0.08],
      stone,
      24,
    );
    if (sideClock?.rotation) sideClock.rotation.z = Math.PI / 2;
    const clockRim = new THREE.Mesh(
      new THREE.TorusGeometry(0.18, 0.019, 8, 24),
      brass,
    );
    clockRim.position.set(0.702, 1.16, 0.08);
    clockRim.rotation.y = Math.PI / 2;
    clockRim.castShadow = true;
    group.add(clockRim);
    beam(group, [0.707, 1.16, 0.08], [0.707, 1.23, 0.12], 0.009, dark, 5);
    beam(group, [0.707, 1.16, 0.08], [0.707, 1.12, -0.01], 0.009, dark, 5);
    box(group, [0.3, 0.022, 0.36], [-0.24, 1.38, 0], snow);
    frontAndBack("MERIDIAN", 0.78, 0.86, "#1d3e66");
    return true;
  }

  if (id === "cedar_dispatch") {
    const ochre = finish("metal", 0x9d6945);
    const rust = finish("roof", 0x6f4b3a);
    const frame = finish("metal", 0x4a5554);
    const parcel = finish("timber", 0x98734f);
    const officeGlass = mat(0x526f72, { roughness: 0.38, metalness: 0.12 });
    foundation(1.39, 1.04);
    box(group, [1.27, 0.76, 0.88], [0, 0.49, 0], ochre);
    box(group, [1.34, 0.11, 0.95], [0, 0.94, 0], rust);
    box(group, [0.47, 0.032, 0.26], [-0.25, 1.01, -0.17], snow);
    // Both faces have loading bays because the approach road is behind this site.
    for (const z of [-0.457, 0.457]) {
      for (const x of [-0.39, 0.04, 0.47]) {
        box(group, [0.31, 0.52, 0.036], [x, 0.38, z], frame);
        for (const y of [0.21, 0.33, 0.45, 0.57])
          box(
            group,
            [0.27, 0.018, 0.044],
            [x, y, z + Math.sign(z) * 0.02],
            mat(0xb8a589, { roughness: 0.77 }),
          );
        box(
          group,
          [0.3, 0.035, 0.07],
          [x, 0.13, z + Math.sign(z) * 0.02],
          dark,
        );
      }
      box(group, [1.27, 0.045, 0.05], [0, 0.78, z], frame);
    }
    // Dispatch office and covered loading dock articulate the camera-side wall.
    box(group, [0.27, 0.89, 0.31], [0.545, 0.57, -0.3], rust);
    box(group, [0.065, 0.36, 0.25], [0.66, 0.63, -0.3], frame);
    box(group, [0.069, 0.27, 0.17], [0.688, 0.63, -0.3], officeGlass);
    box(group, [0.071, 0.027, 0.18], [0.694, 0.63, -0.3], frame);
    sideOpening(0.637, 0.43, 0.18, 0.36, 0.49, frame, ochre);
    for (const z of [0.05, 0.18, 0.31]) {
      box(
        group,
        [0.069, 0.018, 0.39],
        [0.684, z + 0.26, 0.18],
        mat(0xb49a78, { roughness: 0.79 }),
      );
    }
    box(group, [0.18, 0.055, 0.78], [0.614, 0.8, 0.05], rust);
    for (const z of [-0.29, 0.33])
      beam(group, [0.686, 0.13, z], [0.686, 0.78, z], 0.023, frame, 5);
    // A narrow roller belt and two parcels occupy the covered service edge.
    box(group, [0.11, 0.055, 0.48], [0.654, 0.24, 0.07], frame);
    for (const z of [-0.11, 0.22]) {
      const wheel = cylinder(
        group,
        0.068,
        0.068,
        0.062,
        [0.683, 0.13, z],
        dark,
        10,
      );
      if (wheel?.rotation) wheel.rotation.z = Math.PI / 2;
    }
    beam(group, [0.685, 0.25, 0.27], [0.685, 0.52, 0.3], 0.018, frame, 5);
    for (const z of [-0.07, 0.15]) {
      box(group, [0.11, 0.12, 0.12], [0.654, 0.33, z], parcel);
      box(group, [0.012, 0.012, 0.12], [0.654, 0.397, z], snow);
    }
    // Parcels, pallet rollers and a small route beacon identify logistics.
    for (const [x, z, h] of [
      [-0.47, -0.3, 0.18],
      [-0.18, -0.28, 0.25],
    ]) {
      box(group, [0.2, h, 0.18], [x, 0.1 + h / 2, z], parcel);
      box(group, [0.04, 0.018, 0.18], [x, 0.1 + h, z], snow);
    }
    cylinder(group, 0.075, 0.075, 0.11, [0.47, 1.08, 0], lamp, 10);
    frontAndBack("CEDAR DISPATCH", 0.79, 1.04, "#553d2e");
    return true;
  }

  if (id === "juniper_retail") {
    const timber = finish("timber", 0x396957);
    const green = finish("roof", 0x345b4c);
    const cream = finish("timber", 0xd8cfad);
    const displayGlass = mat(0x789f90, {
      roughness: 0.28,
      metalness: 0.14,
      emissive: 0x385747,
      emissiveIntensity: 0.15,
    });
    const canopyGreen = mat(0x286548, { roughness: 0.87 });
    const canopyOchre = mat(0xf1c56c, { roughness: 0.88 });
    foundation(1.38, 1.04);
    box(group, [1.2, 0.77, 0.77], [0, 0.5, 0], timber);
    for (const x of [-0.52, -0.26, 0, 0.26, 0.52]) {
      for (const z of [-0.4, 0.4])
        box(group, [0.035, 0.76, 0.035], [x, 0.5, z], cream);
    }
    // A lean-to cool room offsets the main gabled shop volume.
    box(group, [0.23, 0.78, 0.31], [0.51, 0.51, -0.24], cream);
    box(group, [0.27, 0.065, 0.36], [0.51, 0.93, -0.24], green);
    sideOpening(0.607, 0.49, 0.15, 0.27, 0.39, displayGlass, cream);
    box(group, [0.07, 0.42, 0.027], [0.666, 0.49, 0.15], green);
    // Two steep roof planes give the little grocer a strong gable from behind.
    for (const side of [-1, 1]) {
      const roof = box(
        group,
        [0.73, 0.06, 0.97],
        [side * 0.31, 1.17, 0],
        green,
      );
      if (roof?.rotation) roof.rotation.z = side * -0.57;
      box(group, [0.17, 0.025, 0.77], [side * 0.21, 1.31, 0], snow);
    }
    for (const z of [-0.405, 0.405]) {
      for (const x of [-0.31, 0.31]) {
        box(group, [0.34, 0.37, 0.042], [x, 0.52, z], green);
        box(
          group,
          [0.29, 0.31, 0.045],
          [x, 0.52, z + Math.sign(z) * 0.026],
          displayGlass,
        );
        box(
          group,
          [0.025, 0.31, 0.05],
          [x, 0.52, z + Math.sign(z) * 0.053],
          cream,
        );
      }
      box(group, [0.16, 0.56, 0.046], [0, 0.39, z], cream);
      box(
        group,
        [0.11, 0.49, 0.05],
        [0, 0.39, z + Math.sign(z) * 0.028],
        green,
      );
      // Stripes on each street-facing canopy stay within the stone pad.
      for (let i = 0; i < 8; i += 1) {
        const x = -0.57 + i * 0.16;
        box(
          group,
          [0.16, 0.043, 0.13],
          [x, 0.84, z + Math.sign(z) * 0.073],
          i % 2 ? canopyGreen : canopyOchre,
        );
        box(
          group,
          [0.16, 0.12, 0.024],
          [x, 0.764, z + Math.sign(z) * 0.131],
          i % 2 ? canopyGreen : canopyOchre,
        );
      }
    }
    for (const x of [-0.5, 0.49]) {
      box(group, [0.2, 0.19, 0.19], [x, 0.2, 0.3], finish("timber", 0x9c744e));
      box(
        group,
        [0.15, 0.035, 0.16],
        [x, 0.31, 0.3],
        mat(0x97b965, { roughness: 0.91 }),
      );
    }
    frontAndBack("JUNIPER", 0.91, 0.81, "#214b3d");
    return true;
  }

  if (id === "northstar_projects") {
    const ivory = finish("concrete", 0xd6d3c8);
    const stone = finish("concrete", 0x909b9a);
    const glass = mat(0x769bab, { roughness: 0.22, metalness: 0.26 });
    const yellow = mat(0xd3a039, { roughness: 0.42, metalness: 0.49 });
    foundation(1.36, 1.02);
    box(group, [1.14, 1.06, 0.83], [0, 0.63, 0], ivory);
    box(group, [1.24, 0.1, 0.92], [0, 1.19, 0], stone);
    for (const z of [-0.432, 0.432]) {
      for (const y of [0.46, 0.84]) {
        pairedWindows([-0.34, 0.05, 0.34], y, z, 0.17, 0.18, glass, stone);
      }
    }
    for (const x of [-0.48, 0.48]) {
      for (const z of [-0.3, 0.3])
        box(group, [0.04, 0.83, 0.05], [x, 0.67, z], stone);
    }
    // Corner glazing and a set-back design studio open the camera-side mass.
    for (const y of [0.46, 0.84]) {
      for (const z of [-0.23, 0.23]) {
        sideOpening(0.567, y, z, 0.2, 0.18, glass, stone);
        box(group, [0.064, 0.023, 0.23], [0.617, y, z], ivory);
      }
    }
    box(group, [0.5, 0.36, 0.41], [-0.27, 1.45, -0.18], ivory);
    box(group, [0.3, 0.2, 0.042], [-0.27, 1.47, 0.047], glass);
    box(group, [0.56, 0.055, 0.47], [-0.27, 1.66, -0.18], stone);
    sign(group, "N / P", [0.62, 1.07, 0.03], 0.28, 0.13, {
      background: "#576967",
      ink: "#f2e2ad",
      yaw: Math.PI / 2,
    });
    // Yellow survey crane: mast, jib, diagonal brace and plumb bob all fit on roof.
    for (const z of [-0.14, 0.08]) {
      beam(group, [0.38, 1.27, z], [0.38, 1.76, z], 0.031, yellow, 6);
      beam(group, [-0.34, 1.75, z], [0.63, 1.75, z], 0.032, yellow, 6);
      beam(group, [0.38, 1.27, z], [-0.34, 1.75, z], 0.022, yellow, 6);
      beam(group, [0.38, 1.27, z], [0.63, 1.75, z], 0.022, yellow, 6);
    }
    for (const x of [-0.34, 0.38, 0.63])
      beam(group, [x, 1.75, -0.14], [x, 1.75, 0.08], 0.015, yellow, 5);
    beam(group, [-0.29, 1.75, -0.03], [-0.29, 1.41, -0.03], 0.011, dark, 5);
    cylinder(group, 0.045, 0.045, 0.07, [-0.29, 1.38, -0.03], yellow, 8);
    box(group, [0.35, 0.022, 0.22], [-0.33, 1.27, 0.2], snow);
    frontAndBack("NORTHSTAR", 1.05, 0.88, "#4f5960");
    return true;
  }

  return false;
}
