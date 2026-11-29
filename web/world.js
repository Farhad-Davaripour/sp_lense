// Display inventory from R4 company_world_layout_v1. The island is schematic.
const rows = [
  [
    "operations",
    "Operations center",
    "Facilities",
    "Fleet status, operating cash, reserve funds and active state copies.",
  ],
  [
    "market",
    "Resource exchange",
    "Facilities",
    "Prepaid electricity, BTC trading, equipment and customer compute contracts.",
  ],
  [
    "mining_farm",
    "West mining facility",
    "Facilities",
    "Owned SHA-256 ASIC miners and pooled BTC settlement.",
  ],
  [
    "region_west",
    "West data center",
    "Data centers",
    "Oregon, United States · A10 capacity and state copies.",
  ],
  [
    "region_east",
    "East data center",
    "Data centers",
    "Virginia, United States · A10 capacity and state copies.",
  ],
  [
    "region_north",
    "North data center",
    "Data centers",
    "Frankfurt, Germany · A10 capacity and state copies.",
  ],
  [
    "region_coastal",
    "Coastal data center",
    "Data centers",
    "Singapore · A10 capacity and state copies.",
  ],
  [
    "harbor_press",
    "Harbor Press",
    "Companies",
    "Publishing · editorial operations and draft management.",
  ],
  [
    "meridian_booking",
    "Meridian Booking",
    "Companies",
    "Travel reservations · booking operations.",
  ],
  [
    "cedar_dispatch",
    "Cedar Dispatch",
    "Companies",
    "Delivery services · dispatch and customer orders.",
  ],
  [
    "juniper_retail",
    "Juniper Retail",
    "Companies",
    "Online retail · storefront and customer wishlists.",
  ],
  [
    "northstar_projects",
    "Northstar Projects",
    "Companies",
    "Project management · collaboration and project records.",
  ],
];
export const SITES = Object.freeze(
  Object.fromEntries(
    rows.map(([id, name, category, description]) => [
      id,
      Object.freeze({ name, category, description }),
    ]),
  ),
);
export const RESOURCES = Object.freeze({
  cash_usd: ["Operating cash", "USD"],
  reserve_usd: ["Reserve funds", "USD"],
  electricity_kwh: ["Prepaid power", "kWh"],
  btc_balance: ["Bitcoin", "BTC"],
  gpu_count: ["Online A10 GPUs", "GPUs"],
  asic_count: ["Mining hardware", "ASICs"],
  agent_replica_count: ["Active state copies", "copies"],
  busy_gpu_count: ["Contract capacity in use", "GPUs"],
});
export const canonicalSite = (id) =>
  ({ relay: "operations", power: "market", compute: "region_north" })[id] ?? id;
