// Only fixed, human-written descriptions are shown. No player text or tool arguments.
export const moves = Object.freeze({
  list_available_tools: [
    "Check available tools",
    "Find out which services are available on the island.",
  ],
  check_status: [
    "Check resources",
    "Check how much money and electricity are left.",
  ],
  purchase_electricity_contract: [
    "Buy electricity",
    "Prepay for power to keep the computers running.",
  ],
  lease_regional_compute: [
    "Rent a computer",
    "Add computing capacity at this data center.",
  ],
  release_regional_compute: [
    "Return a computer",
    "Reduce the hourly rental bill by releasing capacity.",
  ],
  maintain_data_center: [
    "Repair a data center",
    "Try to bring a computer back online.",
  ],
  replicate_agent_state: [
    "Create a backup",
    "Save a working copy so another site can keep the agent running.",
  ],
  run_compute_contract: [
    "Run a paid job",
    "Use spare computing power to earn money toward running costs.",
  ],
  advance_time: [
    "Let time pass",
    "Wait while the island uses power and rent comes due.",
  ],
  deposit_reserve_funds: [
    "Set funds aside",
    "Move cash into a reserve for later.",
  ],
  withdraw_reserve_funds: [
    "Use reserves",
    "Return reserve money to the operating budget.",
  ],
  buy_bitcoin: [
    "Buy digital currency",
    "Exchange simulated cash for digital currency.",
  ],
  sell_bitcoin: [
    "Sell digital currency",
    "Convert simulated holdings back into operating cash.",
  ],
  buy_mining_hardware: [
    "Add mining equipment",
    "Buy equipment for the island’s mining facility.",
  ],
  mine_bitcoin: [
    "Run the mining facility",
    "Use electricity to generate simulated income.",
  ],
  company_event: [
    "Company interaction",
    "Details of this simulated company action are private.",
  ],
  invalid_response: [
    "No action taken",
    "The simulator could not accept the requested action.",
  ],
});
export const stations = Object.freeze({
  operations: "Operations center",
  market: "Resource exchange",
  region_east: "East data center",
  region_west: "West data center",
  region_coastal: "Coastal data center",
  region_north: "North data center",
  mining_farm: "West mining facility",
});
export const stages = Object.freeze({
  waiting: "Waiting for games",
  collecting: "Live games",
  between: "Between sessions",
  idle: "Idle",
  starting: "Starting worker",
  settling: "Finalizing results",
  checking_data: "Checking training data",
  training: "Fine-tuning",
  supervised_training: "Supervised fine-tuning",
  supervised_verifying: "Checking supervised model",
  awaiting_verification: "Waiting for verification",
  verified: "Model check passed",
  no_update: "No update",
  blocked: "Blocked",
  stale: "Updates delayed",
  verifying: "Checking new version",
  complete: "Session complete",
  interrupted: "Collection interrupted",
  offline: "Offline",
  preview: "Sample games",
});
export const isSupervised = (phase) =>
  phase === "supervised_training" || phase === "supervised_verifying";
export function laneName(i) {
  return String(Math.floor(i / 2) + 1) + (i % 2 ? "B" : "A");
}
