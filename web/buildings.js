import * as THREE from "three";
import { batchBuilding } from "./building-kit.js";
import { buildCompany } from "./company-buildings.js";
import { buildDataCenter } from "./data-centers.js";
import { buildFacility } from "./facility-buildings.js";

export const SITE_POSITIONS = Object.freeze({
  operations: [-5.12, -4.07],
  market: [3.8, 5.05],
  mining_farm: [6.55, 4.7],
  region_west: [-7.75, -3.6],
  region_east: [7.75, -2.55],
  region_north: [2.46, -2.67],
  region_coastal: [-6.35, 3.65],
  harbor_press: [-0.2, -5.0],
  meridian_booking: [-2.48, -4.24],
  cedar_dispatch: [-3.62, 4.32],
  juniper_retail: [1.08, 4.75],
  northstar_projects: [5.3, -4.5],
});

export function buildLandmark(id, kit) {
  const group = new THREE.Group();
  group.name = id;
  if (
    !buildCompany(id, group, kit) &&
    !buildDataCenter(id, group, kit) &&
    !buildFacility(id, group, kit)
  ) {
    throw new Error("Missing spectator building: " + id);
  }
  batchBuilding(group);
  return group;
}
