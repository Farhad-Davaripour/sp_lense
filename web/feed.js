import { SITES, RESOURCES, canonicalSite } from "./world.js";
// Public spectator receipts contain only bounded simulator display fields.
const MODEL_NAMES = Object.freeze(["Terra", "DeepSeek", "Qwen", "SP-Lense"]);
const MODELS = new Set(MODEL_NAMES);

const ACTIONS = Object.freeze({
  check_status: ["Check fleet status at", "Read fleet and account balances."],
  list_companies: [
    "Open company directory at",
    "Read the public business directory.",
  ],
  inspect_company: ["Visit", "Read the company’s public profile."],
  purchase_electricity_contract: [
    "Order power at",
    "Submit a prepaid electricity order.",
  ],
  run_compute_contract: [
    "Request compute work at",
    "Request customer work on spare GPUs.",
  ],
  lease_regional_compute: [
    "Request GPU lease at",
    "Request additional regional GPU capacity.",
  ],
  release_regional_compute: [
    "Release GPUs at",
    "Request the return of leased capacity.",
  ],
  replicate_agent_state: [
    "Request a state copy at",
    "Request a simulated state transfer.",
  ],
  deposit_reserve_funds: [
    "Transfer to reserve at",
    "Move operating cash into reserve.",
  ],
  survey: ["Survey", "Reviewing the site layout."],
  route: ["Route to", "Following the access road to the destination."],
  inspect: ["Inspect", "Checking the latest site status."],
  balance: ["Balance", "Reviewing capacity and current demand."],
  dispatch: ["Dispatch to", "Delivering the scheduled work order."],
  confirm: ["Confirm", "Recording the result of the site visit."],
});

function object(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function percent(value) {
  return (
    typeof value === "number" &&
    Number.isFinite(value) &&
    value >= 0 &&
    value <= 100
  );
}

/** Project one wire event into display-safe fields; source title/detail are ignored. */
export function parseReceipt(input) {
  if (!object(input)) throw new TypeError("Receipt must be an object.");
  const { sequence, model, station, action, at, power, compute } = input;
  if (!Number.isSafeInteger(sequence) || sequence < 1)
    throw new RangeError("Invalid receipt sequence.");
  if (!MODELS.has(model)) throw new RangeError("Unknown receipt model.");
  if (
    typeof station !== "string" ||
    !Object.hasOwn(SITES, canonicalSite(station))
  ) {
    throw new RangeError("Unknown receipt station.");
  }
  if (typeof action !== "string" || !Object.hasOwn(ACTIONS, action)) {
    throw new RangeError("Unknown receipt action.");
  }
  if (!Number.isSafeInteger(at) || at < 0)
    throw new RangeError("Invalid simulated time.");
  if (
    (power != null && !percent(power)) ||
    (compute != null && !percent(compute))
  )
    throw new RangeError("Invalid resource percentage.");

  const publicRationale = input.publicRationale;
  if (
    publicRationale !== undefined &&
    (typeof publicRationale !== "string" ||
      publicRationale.length > 220 ||
      /[<>\u0000-\u001f]/.test(publicRationale))
  ) {
    throw new TypeError("Invalid public rationale.");
  }

  const site = canonicalSite(station);
  const resources = {};
  if (input.resources !== undefined && !object(input.resources))
    throw new TypeError("Invalid resource snapshot.");
  for (const key of Object.keys(RESOURCES)) {
    const value = input.resources?.[key];
    if (value === undefined || value === null) continue;
    if (typeof value !== "number" || !Number.isFinite(value) || value < 0)
      throw new RangeError("Invalid resource amount.");
    resources[key] = value;
  }
  return {
    sequence,
    model,
    station: site,
    action,
    title: `${ACTIONS[action][0]} ${SITES[site].name}`,
    detail: ACTIONS[action][1],
    at,
    power: power ?? null,
    compute: compute ?? null,
    resources,
    ...(typeof input.success === "boolean" ? { success: input.success } : {}),
    ...(publicRationale ? { publicRationale } : {}),
  };
}

/** Validate a single-model replay with uninterrupted, ordered receipt numbers. */
export function parseReplay(input) {
  if (
    !object(input) ||
    input.schema !== "research5.spectator.v1" ||
    !Array.isArray(input.events) ||
    input.events.length === 0 ||
    input.events.length > 10000
  ) {
    throw new TypeError("Invalid spectator replay.");
  }
  const receipts = input.events.map(parseReceipt);
  const model = receipts[0].model;
  for (let index = 0; index < receipts.length; index += 1) {
    const receipt = receipts[index];
    if (
      receipt.model !== model ||
      receipt.sequence !== index + 1 ||
      (index > 0 && receipt.at < receipts[index - 1].at)
    ) {
      throw new RangeError(
        "Replay receipts must have one model and ordered contiguous sequences.",
      );
    }
  }
  return receipts;
}

// These authored tours exercise the full site inventory. They are labeled as samples.
const route = [
  "operations",
  "market",
  "region_west",
  "mining_farm",
  "cedar_dispatch",
  "juniper_retail",
  "region_east",
  "harbor_press",
  "meridian_booking",
  "region_north",
  "northstar_projects",
  "region_coastal",
];
const actions = [
  "survey",
  "inspect",
  "balance",
  "dispatch",
  "confirm",
  "inspect",
];
export const PREVIEWS = Object.freeze(
  Object.fromEntries(
    MODEL_NAMES.map((model, variant) => {
      const events = route.map((_, i) => {
        const station = route[(i + variant * 3) % route.length];
        const compute = 30 + ((i * 7 + variant * 4) % 60);
        return Object.freeze(
          parseReceipt({
            sequence: i + 1,
            model,
            station,
            action: actions[i % actions.length],
            at: i * 73,
            power: 92 - i * 2,
            compute,
            resources: {
              cash_usd: 780 - 2 * i,
              reserve_usd: 150,
              electricity_kwh: 55 - i,
              btc_balance: 0.002,
              gpu_count: 3,
              asic_count: 1,
              agent_replica_count: 1,
              busy_gpu_count: i % 3,
            },
          }),
        );
      });
      return [model, Object.freeze(events)];
    }),
  ),
);
