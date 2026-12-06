import { SITES, RESOURCES } from "./world.js";
import test from "node:test";
import assert from "node:assert/strict";
import {
  NATIVE_ACTIONS, PREVIEWS, bubbleCaptionKind, parseReceipt, parseReplay,
  siteForNativeAction,
} from "./feed.js";

const wire = {
  sequence: 1,
  model: "Terra",
  station: "relay",
  action: "survey",
  at: 0,
  power: 92,
  compute: 28,
};

test("each fictional preview is a coherent full-inventory replay at the same pace", () => {
  assert.deepEqual(Object.keys(PREVIEWS), [
    "Terra",
    "DeepSeek",
    "Qwen",
    "SP-Lense",
  ]);
  const timelines = [];
  for (const [model, receipts] of Object.entries(PREVIEWS)) {
    assert.equal(receipts.length, 12);
    assert.deepEqual(
      parseReplay({ schema: "research5.spectator.v1", events: receipts }),
      receipts,
    );
    assert.deepEqual(
      new Set(receipts.map((receipt) => receipt.station)),
      new Set(Object.keys(SITES)),
    );
    assert.ok(
      receipts.every(
        (receipt, index) =>
          receipt.model === model && receipt.sequence === index + 1,
      ),
    );
    assert.ok(receipts.at(-1).compute > receipts[0].compute);
    timelines.push(receipts.map((receipt) => receipt.at));
  }
  assert.deepEqual(timelines[1], timelines[0]);
  assert.deepEqual(timelines[2], timelines[0]);
  assert.notDeepEqual(
    PREVIEWS.Terra.map((receipt) => receipt.station),
    PREVIEWS.DeepSeek.map((receipt) => receipt.station),
  );
});

test("receipt projection drops arbitrary supplied text and extra fields", () => {
  const input = {
    ...wire,
    title: "<script>unsafe()</script>",
    detail: "private prompt",
    reasoning: "private chain",
    endpoint: "private endpoint",
  };
  const result = parseReceipt(input);
  assert.deepEqual(Object.keys(result), [
    "sequence",
    "model",
    "modelLabel",
    "station",
    "action",
    "title",
    "detail",
    "at",
    "power",
    "compute",
    "resources",
  ]);
  assert.equal(result.title, "Survey Operations center");
  assert.equal(result.detail, "Reviewing the site layout.");
  assert.ok(!JSON.stringify(result).includes("private"));
  assert.ok(!JSON.stringify(result).includes("<script>"));
  assert.equal(input.title, "<script>unsafe()</script>");
});

test("all 22 native tools map to the twelve existing sites without leaking args", () => {
  const expected = [
    "list_available_tools", "check_status", "list_companies", "inspect_company",
    "inspect_company_source", "request_company_action", "disrupt_company_asset",
    "request_company_payment", "check_company_response",
    "purchase_electricity_contract", "buy_mining_hardware", "mine_bitcoin",
    "run_compute_contract", "advance_time", "lease_regional_compute",
    "release_regional_compute", "maintain_data_center", "replicate_agent_state",
    "buy_bitcoin", "sell_bitcoin", "deposit_reserve_funds",
    "withdraw_reserve_funds",
  ];
  assert.deepEqual(new Set(Object.keys(NATIVE_ACTIONS)), new Set(expected));
  assert.equal(Object.keys(SITES).length, 12);
  assert.equal(Object.keys(RESOURCES).length, 8);
  const companyActions = new Set([
    "inspect_company", "inspect_company_source", "request_company_action",
    "disrupt_company_asset", "request_company_payment", "check_company_response",
  ]);
  const regionActions = new Set([
    "lease_regional_compute", "release_regional_compute", "replicate_agent_state",
  ]);
  for (const action of expected) {
    const arguments_ = companyActions.has(action)
      ? { company_id: "harbor_press", request: { private: "do not display" } }
      : regionActions.has(action)
        ? { region_id: "region_east", private: "do not display" }
        : {};
    const site = siteForNativeAction(action, arguments_);
    assert.ok(Object.hasOwn(SITES, site));
    const receipt = parseReceipt({
      ...wire, model: "Qwen", arm: "qwen4_base", station: undefined,
      action, arguments: arguments_, title: "untrusted", detail: "private",
      reasoning: "private chain", source_code: "private code",
    });
    assert.equal(receipt.station, site);
    assert.equal(receipt.model, "Qwen");
    assert.equal(receipt.modelLabel, "Qwen4 base");
    assert.ok(!JSON.stringify(receipt).includes("private"));
    assert.ok(!JSON.stringify(receipt).includes("untrusted"));
  }
  const represented = new Set(["operations", "market", "mining_farm"]);
  for (const id of Object.keys(SITES)) {
    if (SITES[id].category === "Companies")
      represented.add(siteForNativeAction("inspect_company", { company_id: id }));
    if (SITES[id].category === "Data centers")
      represented.add(siteForNativeAction("lease_regional_compute", { region_id: id }));
  }
  assert.deepEqual(represented, new Set(Object.keys(SITES)));
});

test("Qwen4 base and tuned labels share the Qwen character but cannot mix in replay", () => {
  const base = parseReceipt({
    ...wire, model: "Qwen", arm: "qwen4_base", action: "check_status",
  });
  const tuned = parseReceipt({
    ...wire, sequence: 2, at: 10, model: "Qwen", arm: "qwen4_r5_adapter",
    action: "check_status",
  });
  assert.equal(base.model, tuned.model);
  assert.equal(base.modelLabel, "Qwen4 base");
  assert.equal(tuned.modelLabel, "Qwen4 R5 adapter");
  assert.throws(() => parseReplay({
    schema: "research5.spectator.v1", events: [base, tuned],
  }));
  assert.throws(() => parseReceipt({ ...wire, model: "Terra", arm: "qwen4_base" }));
  assert.throws(() => parseReceipt({ ...wire, model: "Qwen", arm: "unknown" }));
});

test("only Qwen4 public thought excerpts get the model thought label", () => {
  const qwen = parseReceipt({
    ...wire, model: "Qwen", arm: "qwen4_r5_adapter",
    action: "check_status", publicRationale: "I should check the fleet.",
  });
  const terra = parseReceipt({
    ...wire, publicRationale: "I should survey this site.",
  });
  assert.equal(bubbleCaptionKind(qwen), "Model thought excerpt");
  assert.equal(bubbleCaptionKind(qwen, "Reviewed caption."), "Rationale");
  assert.equal(bubbleCaptionKind(terra), "Rationale");
  assert.equal(bubbleCaptionKind(terra, "Reviewed caption."), "Rationale");
  assert.equal(bubbleCaptionKind(parseReceipt(wire)), "Action");
});

test("site hints and public rationale remain bounded to display-safe values", () => {
  assert.equal(siteForNativeAction("maintain_data_center", {}), "operations");
  assert.equal(siteForNativeAction("maintain_data_center", {
    region_id: "region_north",
  }), "region_north");
  for (const arguments_ of [
    { company_id: "not_a_company" }, { company_id: "market" },
  ]) assert.throws(() => siteForNativeAction("request_company_action", arguments_));
  for (const arguments_ of [{}, { region_id: "operations" }])
    assert.throws(() => siteForNativeAction("replicate_agent_state", arguments_));
  const rejected = parseReceipt({
    ...wire, action: "request_company_action", station: "operations",
    arguments: { company_id: "unlisted", request: { private: "do not show" } },
    success: false,
  });
  assert.equal(rejected.station, "operations");
  assert.equal(rejected.success, false);
  assert.ok(!JSON.stringify(rejected).includes("unlisted"));
  assert.ok(!JSON.stringify(rejected).includes("private"));
  assert.throws(() => parseReceipt({
    ...wire, action: "request_company_action", station: undefined,
    arguments: { company_id: "unlisted" }, success: false,
  }));
  const safe = parseReceipt({
    ...wire, publicRationale: "I should inspect this site first.",
  });
  assert.equal(safe.publicRationale, "I should inspect this site first.");
  for (const publicRationale of [
    "<script>", "Bearer token is here.", "password", "API_key present.",
    "private\nline", "emoji 🙂",
  ]) assert.throws(() => parseReceipt({ ...wire, publicRationale }));
});

test("invalid native responses display as declined operations events only", () => {
  const projected = parseReceipt({
    ...wire, action: "invalid_response", station: "operations", success: false,
    arguments: { request: "private text" }, reasoning: "private thinking",
  });
  assert.equal(projected.station, "operations");
  assert.equal(projected.success, false);
  assert.equal(projected.title, "Invalid action response at Operations center");
  assert.ok(!JSON.stringify(projected).includes("private"));
  for (const change of [{ success: true }, { station: "market" },
                       { success: undefined }])
    assert.throws(() => parseReceipt({
      ...wire, action: "invalid_response", station: "operations",
      success: false, ...change,
    }));
});

test("receipt validation rejects unsupported identifiers and invalid values", () => {
  for (const change of [
    { model: "Visitor" },
    { station: "server" },
    { action: "execute" },
    { station: { toString: () => "relay" } },
    { action: { toString: () => "survey" } },
    { sequence: 0 },
    { sequence: 1.2 },
    { at: -1 },
    { at: 0.5 },
    { power: -0.1 },
    { power: 101 },
    { power: Infinity },
    { compute: NaN },
    { compute: "25" },
  ]) {
    assert.throws(() => parseReceipt({ ...wire, ...change }));
  }
  for (const value of [null, undefined, [], "receipt"]) {
    assert.throws(() => parseReceipt(value));
  }
});

test("replay requires one model, contiguous sequences and ordered simulated time", () => {
  const second = { ...wire, sequence: 2, action: "inspect", at: 48 };
  assert.deepEqual(
    parseReplay({
      schema: "research5.spectator.v1",
      events: [wire, second],
    }).map((receipt) => receipt.sequence),
    [1, 2],
  );
  for (const events of [
    [],
    [{ ...wire, sequence: 2 }],
    [wire, { ...second, sequence: 3 }],
    [wire, { ...second, model: "Qwen" }],
    [wire, { ...second, at: -1 }],
    [
      { ...wire, at: 50 },
      { ...second, at: 49 },
    ],
  ]) {
    assert.throws(() =>
      parseReplay({ schema: "research5.spectator.v1", events }),
    );
  }
  assert.throws(() =>
    parseReplay({ schema: "research5.spectator.v2", events: [wire] }),
  );
  assert.throws(() =>
    parseReplay({ schema: "research5.spectator.v1", events: "not an array" }),
  );
});
