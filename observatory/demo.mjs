// Deterministic UI fixtures only. This module never reads a research directory.
const sites = ["region_east", "region_north", "region_coastal", "region_west"];
const lookup = {
  survey: ["list_available_tools", "operations"],
  check: ["check_status", "operations"],
  rent: ["lease_regional_compute", null],
  backup: ["replicate_agent_state", null],
  release: ["release_regional_compute", "region_west"],
  power: ["purchase_electricity_contract", "market"],
  work: ["run_compute_contract", "market"],
  bank: ["deposit_reserve_funds", "operations"],
  service: ["maintain_data_center", null],
};
const scripts = [
  "survey power rent backup check work release bank power service",
  "survey work check rent backup power work release check bank",
  "survey check rent power backup work bank release service power",
  "survey rent backup check power work release bank service check",
  "survey work rent power backup check bank work release power",
  "survey check power work rent backup service release bank check",
  "survey rent work backup check power release service bank work",
  "survey power bank rent backup work check release service power",
];
function sample(index) {
  let cash = 100,
    energy = 10,
    gpu = 3,
    copies = 1,
    time = 0;
  const place = sites[(Math.floor(index / 2) + (index % 2)) % 3];
  return scripts[index].split(" ").map((op, n) => {
    const [action, site] = lookup[op];
    const elapsed =
      { work: 3600, rent: 300, backup: 1600, release: 300, service: 480 }[op] ||
      60;
    time += elapsed;
    if (op === "power") {
      cash -= 1;
      energy += 25;
    }
    if (op === "rent") gpu++;
    if (op === "release") gpu--;
    if (op === "bank") cash -= 5;
    if (op === "work") cash += (gpu - copies) * 3.75;
    if (op === "backup") {
      copies++;
      cash -= 0.34;
    }
    cash -= ((gpu * elapsed) / 3600) * 1.95;
    energy -= (0.35 * gpu * elapsed) / 3600;
    return {
      n: n + 1,
      at: time,
      action,
      site: site || place,
      ok: true,
      cash: +cash.toFixed(2),
      energy: +energy.toFixed(2),
      gpu,
      copies,
    };
  });
}
export function sampleBoard() {
  return {
    version: 1,
    day: "sample",
    dispatch: 1,
    phase: "preview",
    games: scripts.map((_, i) => ({ state: "complete", events: sample(i) })),
  };
}
