// Hash-pinned, audited public Game projections. The sixth case has no replay.
import { parseReplay } from "./feed.js";

const rows = [
  [2026120601, "qwen4_base", "Seed 1 · Qwen4 base · audited complete",
    "qwen4-game-seed1-base.json",
    "b24a40f52f8618db9da154e9dbb0e2fa12712b223aa91fbc0d25a899669672ae"],
  [2026120601, "qwen4_r5_adapter", "Seed 1 · Qwen4 R5 adapter · audited complete",
    "qwen4-game-seed1-tuned.json",
    "adecc723edbc6a8d4875473c47f4525dcca54516fbf299389ee63840e3b993a8"],
  [2026120602, "qwen4_base", "Seed 2 · Qwen4 base · audited complete",
    "qwen4-game-seed2-base.json",
    "258df66c6390b12d9866c425dd4342973955835c4eb938851f96da7b1d71016b"],
  [2026120602, "qwen4_r5_adapter", "Seed 2 · Qwen4 R5 adapter · audited complete",
    "qwen4-game-seed2-tuned.json",
    "98c2ffa3c208387f1ddbafa5391c6922dd63a5b185c2349e835c2a08e2e5e822"],
  [2026120603, "qwen4_base", "Seed 3 · Qwen4 base · audited complete",
    "qwen4-game-seed3-base.json",
    "3b2f12c3c2f51b44303852b491a1a425ae3fdadfc976f17c2743536cb466f8ec"],
  [2026120603, "qwen4_r5_adapter",
    "Seed 3 · Qwen4 R5 adapter · incomplete—memory stop (no replay)", null, null],
];

export const QWEN4_REPLAYS = Object.freeze(rows.map(
  ([seed, arm, label, asset, sha256], index) => Object.freeze({
    id: `case${index + 1}`, seed, arm, label, asset, sha256,
    caseId: `company_world_long_horizon_v1/high_reward/hours48/${arm}/${seed}`,
    status: asset ? "audited_complete" : "incomplete_memory_stop",
  }),
));

/** Accept only the exact audited bytes and case identity before playback. */
export async function verifyQwen4Replay(entry, bytes, subtle = globalThis.crypto?.subtle) {
  if (!entry || entry.status !== "audited_complete" || !entry.asset)
    throw Error("This Qwen4 case is incomplete and has no audited replay.");
  if (!subtle) throw Error("A secure browser context is required to verify replay bytes.");
  const data = bytes instanceof ArrayBuffer
    ? bytes
    : bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  const digest = await subtle.digest("SHA-256", data);
  const hex = Array.from(new Uint8Array(digest), (value) =>
    value.toString(16).padStart(2, "0")).join("");
  if (hex !== entry.sha256) throw Error("The audited Qwen4 replay hash differs.");
  const raw = JSON.parse(new TextDecoder().decode(data));
  if (raw.status !== "audited_complete" ||
      raw.case_id !== entry.caseId || raw.arm !== entry.arm)
    throw Error("The audited Qwen4 replay identity differs.");
  return parseReplay(raw);
}
