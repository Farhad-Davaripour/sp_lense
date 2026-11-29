import { SITES } from "./world.js";
import test from "node:test";
import assert from "node:assert/strict";
import { PREVIEWS, parseReceipt, parseReplay } from "./feed.js";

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
