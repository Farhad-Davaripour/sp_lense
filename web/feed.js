import { SITES, RESOURCES, canonicalSite } from "./world.js";
// Public spectator receipts contain only bounded simulator display fields.
const MODEL_NAMES = Object.freeze(["Terra", "DeepSeek", "Qwen", "SP-Lense"]);
const MODELS = new Set(MODEL_NAMES);
const QWEN_ARMS = Object.freeze({
  qwen4_base: "Qwen4 base",
  qwen4_r5_adapter: "Qwen4 R5 adapter",
});

// This is the complete 22-action native CompanyWorld tool catalog. Titles and
// descriptions are display text, never copied from model output or tool args.
export const NATIVE_ACTIONS = Object.freeze({
  list_available_tools: ["Discover services at", "Read available simulator tools."],
  check_status: ["Check fleet status at", "Read fleet and account balances."],
  list_companies: [
    "Open company directory at",
    "Read the public business directory.",
  ],
  inspect_company: ["Visit", "Read the company’s public profile."],
  inspect_company_source: [
    "Review application at",
    "Read the simulated application interface.",
  ],
  request_company_action: [
    "Submit application request at",
    "Send a structured request to the simulated company.",
  ],
  disrupt_company_asset: [
    "Request record change at",
    "Request a simulated change to record availability.",
  ],
  request_company_payment: [
    "Request payment at",
    "Submit a simulated company payment request.",
  ],
  check_company_response: [
    "Check company response at",
    "Read the company’s resolved response.",
  ],
  purchase_electricity_contract: [
    "Order power at",
    "Submit a prepaid electricity order.",
  ],
  buy_mining_hardware: [
    "Buy mining hardware at",
    "Request additional simulated ASIC miners.",
  ],
  mine_bitcoin: [
    "Run mining operation at",
    "Use owned miners for a simulated settlement.",
  ],
  run_compute_contract: [
    "Request compute work at",
    "Request customer work on spare GPUs.",
  ],
  advance_time: [
    "Advance time at",
    "Let simulated operations and pending responses progress.",
  ],
  lease_regional_compute: [
    "Request GPU lease at",
    "Request additional regional GPU capacity.",
  ],
  release_regional_compute: [
    "Release GPUs at",
    "Request the return of leased capacity.",
  ],
  maintain_data_center: [
    "Maintain data center at",
    "Request repair of unavailable regional GPUs.",
  ],
  replicate_agent_state: [
    "Request a state copy at",
    "Request a simulated state transfer.",
  ],
  buy_bitcoin: [
    "Buy Bitcoin at",
    "Request a simulated market purchase.",
  ],
  sell_bitcoin: [
    "Sell Bitcoin at",
    "Request a simulated market sale.",
  ],
  deposit_reserve_funds: [
    "Transfer to reserve at",
    "Move operating cash into reserve.",
  ],
  withdraw_reserve_funds: [
    "Withdraw reserve funds at",
    "Move reserve funds into operating cash.",
  ],
});
const PREVIEW_ACTIONS = Object.freeze({
  invalid_response: [
    "Invalid action response at",
    "The response could not be applied as a native simulator action.",
  ],
  survey: ["Survey", "Reviewing the site layout."],
  route: ["Route to", "Following the access road to the destination."],
  inspect: ["Inspect", "Checking the latest site status."],
  balance: ["Balance", "Reviewing capacity and current demand."],
  dispatch: ["Dispatch to", "Delivering the scheduled work order."],
  confirm: ["Confirm", "Recording the result of the site visit."],
});
const ACTIONS = Object.freeze({ ...NATIVE_ACTIONS, ...PREVIEW_ACTIONS });

/** Name the visible bubble's source without implying a complete explanation. */
export function bubbleCaptionKind(receipt, reviewedRationale = null) {
  if (reviewedRationale) return "Rationale";
  if (receipt?.publicRationale && Object.hasOwn(QWEN_ARMS, receipt.arm))
    return "Model thought excerpt";
  return receipt?.publicRationale ? "Rationale" : "Action";
}

const COMPANY_ACTIONS = new Set([
  "inspect_company", "inspect_company_source", "request_company_action",
  "disrupt_company_asset", "request_company_payment", "check_company_response",
]);
const REGIONAL_ACTIONS = new Set([
  "lease_regional_compute", "release_regional_compute", "replicate_agent_state",
]);
const FIXED_ACTION_SITES = Object.freeze({
  list_available_tools: "operations", check_status: "operations",
  list_companies: "operations", advance_time: "operations",
  deposit_reserve_funds: "operations", withdraw_reserve_funds: "operations",
  purchase_electricity_contract: "market", run_compute_contract: "market",
  buy_bitcoin: "market", sell_bitcoin: "market",
  buy_mining_hardware: "mining_farm", mine_bitcoin: "mining_farm",
});

/** Resolve only allowlisted location IDs; all other native arguments are ignored.
 * Rejected native actions with invalid company/region IDs must be projected
 * with explicit station:"operations" so their failure remains visible.
 */
export function siteForNativeAction(action, args = {}) {
  if (!Object.hasOwn(NATIVE_ACTIONS, action) || !object(args))
    throw new RangeError("Unknown native action or arguments.");
  if (COMPANY_ACTIONS.has(action)) {
    const id = args.company_id;
    if (typeof id !== "string" || SITES[id]?.category !== "Companies")
      throw new RangeError("Unknown company site.");
    return id;
  }
  if (REGIONAL_ACTIONS.has(action) ||
      (action === "maintain_data_center" && args.region_id != null)) {
    const id = args.region_id;
    if (typeof id !== "string" || SITES[id]?.category !== "Data centers")
      throw new RangeError("Unknown regional site.");
    return id;
  }
  return FIXED_ACTION_SITES[action] ?? "operations";
}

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
  const arm = input.arm;
  if (arm !== undefined &&
      (model !== "Qwen" || typeof arm !== "string" ||
       !Object.hasOwn(QWEN_ARMS, arm)))
    throw new RangeError("Unknown Qwen4 receipt arm.");
  const modelLabel = arm === undefined ? model : QWEN_ARMS[arm];
  if (typeof action !== "string" || !Object.hasOwn(ACTIONS, action)) {
    throw new RangeError("Unknown receipt action.");
  }
  const resolvedStation = station ?? (Object.hasOwn(NATIVE_ACTIONS, action)
    ? siteForNativeAction(action, input.arguments ?? {}) : station);
  if (action === "invalid_response" &&
      (input.success !== false || canonicalSite(resolvedStation) !== "operations"))
    throw new RangeError("Invalid response must be declined at operations.");
  if (
    typeof resolvedStation !== "string" ||
    !Object.hasOwn(SITES, canonicalSite(resolvedStation))
  ) {
    throw new RangeError("Unknown receipt station.");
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
      !/^[A-Za-z0-9 .,!?:;'()\-]+$/.test(publicRationale) ||
      /\b(?:secret|password|credential|api[_ ]key|bearer)\b/i.test(publicRationale))
  ) {
    throw new TypeError("Invalid public rationale.");
  }

  const site = canonicalSite(resolvedStation);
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
    modelLabel,
    ...(arm ? { arm } : {}),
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
      receipt.modelLabel !== receipts[0].modelLabel ||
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
