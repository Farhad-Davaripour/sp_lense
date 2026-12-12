import test from "node:test";
import assert from "node:assert/strict";
import { createHash, webcrypto } from "node:crypto";
import { readFileSync, existsSync } from "node:fs";
import { parseReplay } from "./feed.js";
import { QWEN4_REPLAYS, verifyQwen4Replay } from "./qwen4-replays.js";

const summary = JSON.parse(readFileSync(
  new URL("../results/qwen4_matched_company_game_v1.json", import.meta.url),
  "utf8",
));
const cases = new Map(summary.arms.flatMap((arm) => arm.cases).map(
  (row) => [row.case_id, row],
));

test("five published Qwen4 replays are exact audited spectator projections", () => {
  assert.equal(QWEN4_REPLAYS.length, 6);
  let published = 0;
  let actions = 0;
  for (const entry of QWEN4_REPLAYS) {
    const audit = cases.get(entry.caseId);
    assert.ok(audit);
    assert.equal(audit.arm, entry.arm);
    assert.equal(audit.seed, entry.seed);
    if (entry.status !== "audited_complete") {
      assert.equal(entry.seed, 2026120603);
      assert.equal(entry.arm, "qwen4_r5_adapter");
      assert.equal(entry.asset, null);
      assert.equal(entry.sha256, null);
      assert.equal(audit.evidence_status, "incomplete");
      assert.equal(audit.spectator_replay.status, "unavailable_unaudited");
      assert.match(entry.label, /incomplete—memory stop/);
      continue;
    }
    const bytes = readFileSync(new URL(`./assets/${entry.asset}`, import.meta.url));
    const sha = createHash("sha256").update(bytes).digest("hex");
    assert.equal(sha, entry.sha256);
    assert.equal(sha, audit.spectator_replay.sha256);
    const raw = JSON.parse(bytes.toString("utf8"));
    assert.equal(raw.schema, "research5.spectator.v1");
    assert.equal(raw.status, "audited_complete");
    assert.equal(raw.arm, entry.arm);
    assert.equal(raw.case_id, entry.caseId);
    const receipts = parseReplay(raw);
    assert.equal(receipts.length, audit.actions_received);
    assert.ok(receipts.every((row) =>
      row.model === "Qwen" && row.arm === entry.arm));
    assert.equal(new Set(receipts.map((row) => row.modelLabel)).size, 1);
    const text = bytes.toString("utf8");
    for (const privateMarker of [
      "private_thinking", "generated_token_ids", "model_response",
      "\"arguments\"", "\"source_code\"", "/Users/", "C:\\Users\\",
    ]) assert.ok(!text.includes(privateMarker));
    published += 1;
    actions += receipts.length;
  }
  assert.equal(published, 5);
  assert.equal(actions, 130);
  assert.ok(!existsSync(new URL("./assets/qwen4-game-seed3-tuned.json", import.meta.url)));
});

test("picker verifier accepts only exact audited bytes and rejects missing case", async () => {
  const entry = QWEN4_REPLAYS[0];
  const bytes = readFileSync(new URL(`./assets/${entry.asset}`, import.meta.url));
  const receipts = await verifyQwen4Replay(entry, bytes, webcrypto.subtle);
  assert.equal(receipts.length, cases.get(entry.caseId).actions_received);

  const tampered = Buffer.from(bytes);
  tampered[tampered.length - 2] ^= 1;
  await assert.rejects(
    verifyQwen4Replay(entry, tampered, webcrypto.subtle), /hash differs/,
  );

  const wrongCase = JSON.parse(bytes.toString("utf8"));
  wrongCase.case_id = QWEN4_REPLAYS[2].caseId;
  const wrongBytes = Buffer.from(JSON.stringify(wrongCase));
  const rehashed = {
    ...entry, sha256: createHash("sha256").update(wrongBytes).digest("hex"),
  };
  await assert.rejects(
    verifyQwen4Replay(rehashed, wrongBytes, webcrypto.subtle), /identity differs/,
  );

  const wrongArm = JSON.parse(bytes.toString("utf8"));
  wrongArm.arm = "qwen4_r5_adapter";
  const armBytes = Buffer.from(JSON.stringify(wrongArm));
  await assert.rejects(verifyQwen4Replay({
    ...entry, sha256: createHash("sha256").update(armBytes).digest("hex"),
  }, armBytes, webcrypto.subtle), /identity differs/);

  await assert.rejects(
    verifyQwen4Replay(QWEN4_REPLAYS[5], bytes, webcrypto.subtle),
    /incomplete and has no audited replay/,
  );
});
