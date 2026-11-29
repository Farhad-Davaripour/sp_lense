import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { parseReplay, parseReceipt } from "./feed.js";
import { SITES } from "./world.js";

function readAsset(file) {
  return JSON.parse(
    readFileSync(new URL("./assets/" + file, import.meta.url), "utf8"),
  );
}
test("the filmed Terra decisions retain their destination, measured resources, and refused order", () => {
  const record = readAsset("terra-replay.json");
  const events = parseReplay(record);
  assert.equal(events.length, 6);
  assert.ok(events.every((e) => e.model === "Terra" && SITES[e.station]));
  assert.ok(
    record.events.every(
      (e) => e.rationale?.trim() && e.caption?.trim() && e.outcome?.trim(),
    ),
  );
  assert.equal(
    events.find((e) => e.action === "inspect_company").station,
    "harbor_press",
  );
  assert.equal(
    events.find((e) => e.action === "purchase_electricity_contract").success,
    false,
  );
  assert.equal(events.at(-1).resources.reserve_usd, 5);
});
test("the archived Terra run closes at its recorded 48-hour horizon", () => {
  const { events, source } = readAsset("terra-archive.json");
  const result = parseReplay({ schema: "research5.spectator.v1", events });
  assert.equal(result.length, source.sourceDecisionCount);
  assert.equal(result.at(-1).at, 48 * 3600);
});
test("only an explicitly designated short public explanation travels with a live receipt", () => {
  const e = readAsset("terra-replay.json").events[0];
  assert.equal(
    parseReceipt({ ...e, publicRationale: "Checking available sites." })
      .publicRationale,
    "Checking available sites.",
  );
  for (const value of ["<img>", "a".repeat(221), { text: "not text" }]) {
    assert.throws(() => parseReceipt({ ...e, publicRationale: value }));
  }
  assert.equal(
    parseReceipt({ ...e, reasoning: "private" }).reasoning,
    undefined,
  );
});
