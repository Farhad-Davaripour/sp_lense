import * as THREE from "three";
// The three large, civilian facilities. Geometry is local to each site's pad;
// the shared world/road graph and the separate communications tower own the rest.

function bar(group, kit, from, to, radius, material) {
  return kit.beam(group, from, to, radius, material, 6);
}

function operations(group, kit) {
  const pad = kit.finish("concrete", 0x9aa7aa);
  const masonry = kit.finish("brick", 0x71838a);
  const metal = kit.finish("metal", 0x667982);
  const roofMat = kit.finish("roof", 0x43575f);
  const frame = kit.mat(0x243b44, { metalness: 0.68, roughness: 0.36 });
  const glass = kit.mat(0x8fd0d8, {
    metalness: 0.06,
    roughness: 0.14,
    transparent: true,
    opacity: 0.74,
  });
  const inside = kit.mat(0x263d43, { roughness: 0.82 });
  const solar = kit.mat(0x28566a, { metalness: 0.25, roughness: 0.18 });
  const solarGrid = kit.mat(0x9dbcc5, { metalness: 0.55, roughness: 0.38 });
  const light = kit.mat(0xffc88b, {
    emissive: 0xe6a05f,
    emissiveIntensity: 0.85,
  });
  const snow = kit.mat(0xdfe9ea, { roughness: 1 });

  // Everything contacting the island stays inside a 3.06 × 2.31 m pad.
  kit.box(group, [3.06, 0.14, 2.31], [0, 0.07, 0], pad);
  kit.box(group, [2.65, 0.94, 1.92], [0, 0.61, -0.03], masonry);
  kit.box(group, [2.72, 0.11, 1.99], [0, 1.12, -0.03], metal);
  // Recessed service entrance, foundation courses, pier blocks, and lintel.
  kit.box(group, [0.61, 0.76, 0.055], [-0.76, 0.53, 0.964], inside);
  kit.box(group, [0.08, 0.15, 0.065], [-0.54, 0.61, 0.998], light);
  kit.box(group, [0.78, 0.085, 0.12], [-0.76, 0.96, 0.984], metal);
  kit.box(group, [0.76, 0.06, 0.14], [-0.76, 1.04, 1.015], roofMat);
  kit.box(group, [0.76, 0.07, 0.1], [-0.76, 0.17, 1.043], pad);
  kit.box(group, [0.65, 0.055, 0.075], [-0.76, 0.12, 1.105], pad);
  for (const x of [-1.16, -0.24, 0.72, 1.16]) {
    kit.box(group, [0.115, 0.94, 0.11], [x, 0.61, 0.968], pad);
  }
  for (const y of [0.25, 0.47, 0.69]) {
    kit.box(group, [1.14, 0.024, 0.035], [0.58, y, 0.958], metal);
  }

  // Cab has floor, spandrel, glazing and interior consoles, rather than a solid cube.
  kit.box(group, [2.29, 0.08, 1.49], [0.09, 1.19, -0.12], inside);
  kit.box(group, [2.29, 0.13, 1.49], [0.09, 1.28, -0.12], metal);
  kit.box(group, [2.29, 0.07, 1.49], [0.09, 1.85, -0.12], inside);
  for (const x of [-0.6, 0.49]) {
    kit.box(group, [0.35, 0.29, 0.2], [x, 1.44, -0.31], inside);
    kit.box(group, [0.29, 0.034, 0.07], [x, 1.55, -0.17], light);
  }
  kit.box(group, [2.22, 0.54, 0.038], [0.09, 1.53, 0.647], glass);
  kit.box(group, [0.038, 0.54, 1.38], [-1.075, 1.53, -0.12], glass);
  kit.box(group, [0.038, 0.54, 1.38], [1.255, 1.53, -0.12], glass);
  kit.box(group, [2.2, 0.54, 0.038], [0.09, 1.53, -0.887], glass);
  for (const x of [-1.05, -0.32, 0.43, 1.21]) {
    kit.box(group, [0.034, 0.66, 0.065], [x, 1.53, 0.66], frame);
  }
  kit.box(group, [2.37, 0.055, 0.075], [0.09, 1.88, 0.66], frame);
  kit.box(group, [2.37, 0.046, 0.075], [0.09, 1.19, 0.66], frame);
  for (const x of [-1.085, 1.265]) {
    for (const z of [-0.76, -0.29, 0.18, 0.58]) {
      kit.box(group, [0.07, 0.68, 0.042], [x, 1.53, z], frame);
    }
    for (const y of [1.2, 1.86]) {
      kit.box(group, [0.069, 0.05, 1.48], [x, y, -0.12], frame);
    }
  }

  // Cantilevered observation walk with fine rails, inside the pad edge.
  kit.box(group, [2.5, 0.075, 0.28], [0.05, 1.15, 0.79], metal);
  for (const x of [-1.16, -0.58, 0, 0.58, 1.16]) {
    bar(group, kit, [x, 1.18, 0.99], [x, 1.71, 0.99], 0.018, frame);
  }
  bar(group, kit, [-1.17, 1.68, 0.99], [1.17, 1.68, 0.99], 0.022, frame);
  bar(group, kit, [-1.17, 1.44, 0.99], [1.17, 1.44, 0.99], 0.013, frame);

  // A genuinely pitched metal canopy with a restrained bank of solar panels.
  const canopy = kit.box(group, [2.7, 0.11, 1.83], [0.08, 2.0, -0.1], roofMat);
  canopy.rotation.x = -0.13;
  for (const x of [-0.76, -0.2, 0.36, 0.92]) {
    const panel = kit.box(group, [0.48, 0.025, 1.09], [x, 2.11, -0.17], solar);
    panel.rotation.x = -0.13;
    const line = kit.box(
      group,
      [0.018, 0.028, 1.09],
      [x, 2.13, -0.17],
      solarGrid,
    );
    line.rotation.x = -0.13;
    for (const z of [-0.46, -0.17, 0.12]) {
      const seam = kit.box(
        group,
        [0.48, 0.028, 0.014],
        [x, 2.13, z],
        solarGrid,
      );
      seam.rotation.x = -0.13;
    }
  }
  kit.box(group, [0.77, 0.024, 0.24], [-0.7, 2.085, -0.85], snow);
  kit.sign(group, "OPERATIONS", [0.62, 0.88, 1.005], 0.81, 0.19, {
    background: "#263b43",
    ink: "#e6f0eb",
  });
  // A sheltered polar entry gallery reaches out from the service floor to
  // the stop. Its canopy and glazed end mark the Operations entrance on approach.
  const gallery = new THREE.Group();
  group.add(gallery);
  gallery.position.set(0.34, 0, 0.93);
  gallery.rotation.y = 0.35;
  const run = 2.5;
  kit.box(gallery, [0.5, 0.09, run], [0, 0.22, run / 2], pad);
  kit.box(gallery, [0.5, 0.26, run], [0, 0.37, run / 2], masonry);
  kit.box(gallery, [0.46, 0.32, run - 0.04], [0, 0.65, run / 2], glass);
  kit.box(gallery, [0.6, 0.07, run + 0.12], [0, 0.85, run / 2], roofMat);
  for (const z of [0.08, 0.67, 1.29, 1.9, 2.43]) {
    for (const x of [-0.24, 0.24])
      kit.box(gallery, [0.035, 0.44, 0.045], [x, 0.63, z], frame);
    if (z === 0.67 || z === 1.9)
      kit.box(gallery, [0.41, 0.24, 0.17], [0, 0.12, z], pad);
  }
  kit.box(gallery, [0.68, 0.07, 0.43], [0, 0.82, run + 0.05], metal);
  kit.box(gallery, [0.28, 0.53, 0.055], [0, 0.47, run + 0.005], frame);
  kit.box(gallery, [0.18, 0.17, 0.04], [0, 0.58, run + 0.05], glass);
  kit.box(gallery, [0.54, 0.1, 0.25], [0, 0.075, run + 0.16], pad);
  kit.sign(gallery, "RELAY", [0, 0.852, run + 0.267], 0.38, 0.075, {
    background: "#244950",
    ink: "#d9f2ef",
  });
}

function exchange(group, kit) {
  const pad = kit.finish("concrete", 0x83949a);
  const house = kit.finish("metal", 0xc5673c);
  const houseRoof = kit.finish("roof", 0x3c4d57);
  const transformer = kit.finish("metal", 0x556870);
  const trim = kit.mat(0x253943, { metalness: 0.65, roughness: 0.4 });
  const copper = kit.mat(0xb6814d, { metalness: 0.68, roughness: 0.34 });
  const insulator = kit.mat(0xd6e0df, { metalness: 0.05, roughness: 0.25 });
  const amber = kit.mat(0xffc36f, {
    emissive: 0xce763d,
    emissiveIntensity: 0.65,
  });
  const snow = kit.mat(0xdce6e8, { roughness: 1 });

  // Compact switchyard: no equipment extends beyond its 2.88 × 2.17 m pad.
  kit.box(group, [2.88, 0.13, 2.17], [0, 0.065, 0], pad);
  kit.box(group, [1.34, 0.085, 1.6], [-0.58, 0.17, -0.01], trim);
  // Orange switchhouse gives the facility its silhouette from a distance.
  kit.box(group, [0.9, 1.24, 0.8], [0.84, 0.75, 0.13], house);
  const roof = kit.box(
    group,
    [1.04, 0.12, 0.92],
    [0.84, 1.44, 0.13],
    houseRoof,
  );
  roof.rotation.x = -0.09;
  kit.box(group, [0.45, 0.78, 0.035], [0.83, 0.57, 0.548], trim);
  kit.box(group, [0.065, 0.07, 0.055], [1.0, 0.64, 0.576], amber);
  for (const y of [0.48, 0.62, 0.76]) {
    kit.box(group, [0.3, 0.028, 0.045], [0.84, y, -0.285], trim);
  }
  kit.sign(group, "POWER / 03", [0.84, 1.14, 0.565], 0.7, 0.15, {
    background: "#293a41",
    ink: "#f8dfb1",
  });

  // Staggered, ribbed transformer tanks on individual plinths fill the switchyard.
  for (const [x, z] of [
    [-0.96, -0.25],
    [-0.15, 0.23],
  ]) {
    kit.box(group, [0.71, 0.13, 0.82], [x, 0.255, z], pad);
    kit.box(group, [0.62, 0.75, 0.7], [x, 0.69, z], transformer);
    kit.box(group, [0.68, 0.07, 0.76], [x, 1.1, z], trim);
    for (const dx of [-0.24, -0.16, -0.08, 0, 0.08, 0.16, 0.24]) {
      kit.box(group, [0.032, 0.5, 0.065], [x + dx, 0.69, z + 0.37], copper);
    }
    for (const side of [-1, 1]) {
      for (const dz of [-0.24, -0.12, 0, 0.12, 0.24]) {
        kit.box(
          group,
          [0.06, 0.46, 0.029],
          [x + side * 0.34, 0.69, z + dz],
          transformer,
        );
      }
    }
    // Three porcelain bushings per tank, each with visible skirts and a coil.
    for (const dx of [-0.19, 0, 0.19]) {
      const px = x + dx,
        pz = z - 0.1;
      kit.cylinder(group, 0.05, 0.06, 0.22, [px, 1.245, pz], insulator, 10);
      for (const y of [1.19, 1.27, 1.34]) {
        kit.cylinder(group, 0.082, 0.082, 0.025, [px, y, pz], insulator, 10);
      }
      for (const y of [1.225, 1.305]) {
        kit.cylinder(group, 0.09, 0.09, 0.012, [px, y, pz], copper, 10);
      }
      kit.cylinder(group, 0.033, 0.033, 0.105, [px, 1.42, pz], copper, 8);
    }
    bar(
      group,
      kit,
      [x - 0.19, 1.47, z - 0.1],
      [x - 0.19, 1.63, -0.68],
      0.018,
      copper,
    );
    bar(
      group,
      kit,
      [x + 0.19, 1.47, z - 0.1],
      [x + 0.19, 1.63, -0.38],
      0.018,
      copper,
    );
  }
  // A low open protective cage reads as mesh while preserving the tank silhouettes.
  for (const x of [-1.32, -0.9, -0.48, -0.06, 0.36]) {
    bar(group, kit, [x, 0.22, 0.82], [x, 1.02, 0.82], 0.014, trim);
  }
  for (const y of [0.48, 0.91]) {
    bar(group, kit, [-1.33, y, 0.82], [0.37, y, 0.82], 0.013, trim);
  }
  for (const x of [-1.32, 0.36]) {
    bar(group, kit, [x, 0.24, -0.82], [x, 1.01, -0.82], 0.014, trim);
    bar(group, kit, [x, 1.01, -0.82], [x, 1.01, 0.82], 0.013, trim);
  }
  // Busbars are attached to insulators, three uprights and the switchhouse roof.
  for (const x of [-1.18, -0.47, 0.18]) {
    bar(group, kit, [x, 0.27, -0.7], [x, 1.48, -0.7], 0.027, trim);
    kit.cylinder(group, 0.045, 0.045, 0.14, [x, 1.53, -0.7], insulator, 10);
  }
  for (const z of [-0.68, -0.38]) {
    bar(group, kit, [-1.2, 1.63, z], [0.2, 1.63, z], 0.021, copper);
  }
  kit.cylinder(group, 0.05, 0.05, 0.17, [0.63, 1.555, -0.13], insulator, 10);
  bar(group, kit, [0.22, 1.63, -0.38], [0.63, 1.63, -0.13], 0.018, copper);
  kit.box(group, [0.43, 0.025, 0.18], [0.84, 1.51, -0.17], snow);
}

function mining(group, kit) {
  const pad = kit.finish("concrete", 0x7c8d93);
  const charcoal = kit.finish("metal", 0x2f3940);
  const roofMat = kit.finish("roof", 0x39434a);
  const rib = kit.mat(0x58666b, { metalness: 0.55, roughness: 0.58 });
  const bronze = kit.mat(0xb2824e, { metalness: 0.7, roughness: 0.38 });
  const black = kit.mat(0x202d33, { metalness: 0.3, roughness: 0.78 });
  const cowl = kit.mat(0xcbdcdb, { metalness: 0.66, roughness: 0.3 });
  const glow = kit.mat(0xf5b966, { emissive: 0xd98742, emissiveIntensity: 1 });
  const snow = kit.mat(0xe1e9e7, { roughness: 1 });

  // The slab stays inside the old 1.6 × 1.4 m mining pad, clear of the road to -z.
  kit.box(group, [1.54, 0.12, 1.18], [0, 0.06, 0], pad);
  kit.box(group, [1.28, 0.82, 0.9], [0, 0.53, 0], charcoal);
  const roof = kit.box(group, [1.43, 0.1, 1.04], [0, 1.0, 0], roofMat);
  roof.rotation.x = -0.095;
  for (const x of [-0.55, -0.41, -0.27, -0.13, 0.01, 0.15, 0.29, 0.43, 0.57]) {
    kit.box(group, [0.018, 0.7, 0.032], [x, 0.55, 0.467], rib);
  }
  for (const z of [-0.36, -0.2, -0.04, 0.12, 0.28, 0.42]) {
    kit.box(group, [0.027, 0.7, 0.032], [0.655, 0.55, z], rib);
  }
  // The +x wall faces the camera: deeply recessed cooling louvers and a fan bay.
  kit.box(group, [0.024, 0.53, 0.43], [0.675, 0.55, -0.2], black);
  for (const y of [0.36, 0.45, 0.54, 0.63, 0.72]) {
    const louver = kit.box(group, [0.024, 0.025, 0.38], [0.694, y, -0.2], rib);
    louver.rotation.z = -0.16;
  }
  const sideRim = kit.cylinder(
    group,
    0.185,
    0.185,
    0.05,
    [0.685, 0.58, 0.25],
    bronze,
    20,
  );
  sideRim.rotation.z = Math.PI / 2;
  const sideRecess = kit.cylinder(
    group,
    0.135,
    0.135,
    0.05,
    [0.72, 0.58, 0.25],
    black,
    20,
  );
  sideRecess.rotation.z = Math.PI / 2;
  for (let i = 0; i < 5; i += 1) {
    const angle = (i * Math.PI * 2) / 5;
    const sideBlade = kit.box(
      group,
      [0.018, 0.085, 0.035],
      [0.752, 0.58 + Math.sin(angle) * 0.065, 0.25 + Math.cos(angle) * 0.065],
      bronze,
    );
    sideBlade.rotation.x = angle;
  }
  for (const y of [0.5, 0.58, 0.66]) {
    kit.box(group, [0.014, 0.012, 0.32], [0.759, y, 0.25], rib);
  }

  // Bronze exhaust fan mounted on the camera-facing +z wall.
  const shroud = kit.cylinder(
    group,
    0.3,
    0.3,
    0.075,
    [-0.22, 0.57, 0.47],
    bronze,
    24,
  );
  shroud.rotation.x = Math.PI / 2;
  const recess = kit.cylinder(
    group,
    0.225,
    0.225,
    0.078,
    [-0.22, 0.57, 0.512],
    black,
    24,
  );
  recess.rotation.x = Math.PI / 2;
  for (let i = 0; i < 6; i += 1) {
    const angle = (i * Math.PI) / 3;
    const blade = kit.box(
      group,
      [0.075, 0.15, 0.022],
      [-0.22 + Math.cos(angle) * 0.1, 0.57 + Math.sin(angle) * 0.1, 0.557],
      bronze,
    );
    blade.rotation.z = angle;
  }
  const hub = kit.cylinder(
    group,
    0.062,
    0.062,
    0.034,
    [-0.22, 0.57, 0.575],
    cowl,
    12,
  );
  hub.rotation.x = Math.PI / 2;
  for (const y of [0.43, 0.57, 0.71]) {
    kit.box(group, [0.46, 0.012, 0.012], [-0.22, y, 0.584], rib);
  }
  kit.box(group, [0.065, 0.064, 0.035], [0.46, 0.48, 0.474], glow);

  // Paired bright cowls make the shed legible even from an overhead camera.
  for (const x of [-0.36, 0.36]) {
    kit.cylinder(group, 0.085, 0.1, 0.34, [x, 1.17, -0.13], cowl, 12);
    kit.cylinder(group, 0.15, 0.12, 0.09, [x, 1.37, -0.13], cowl, 12);
    kit.box(group, [0.21, 0.025, 0.2], [x, 1.43, -0.13], roofMat);
  }
  kit.box(group, [0.27, 0.018, 0.17], [0.4, 1.075, 0.24], snow);
  kit.sign(group, "ASIC / WEST", [0.4, 0.82, 0.505], 0.49, 0.13, {
    background: "#253137",
    ink: "#eac48f",
  });
}

/** Add the requested facility at a group origin on ground y=0. */
export function buildFacility(id, group, kit) {
  if (id === "operations") operations(group, kit);
  else if (id === "market") exchange(group, kit);
  else if (id === "mining_farm") mining(group, kit);
  else return false;
  return true;
}
