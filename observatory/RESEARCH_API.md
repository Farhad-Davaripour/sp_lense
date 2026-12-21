# Research summaries v1

POST /internal/research uses the existing board key, headers and exact observatory-v1 signature over the raw UTF-8 bytes. Max 512 KiB. POST /internal/research/verify validates only. GET /api/research returns {version:1,days:[...]} with newest days first. No secrets or paths. Status 200 on success (including an identical retry), 401 invalid signature, 422 bad schema, 409 stale or truncated history.

One full record per Alberta study day per POST. All timestamps are integer UTC milliseconds, all dates YYYY-MM-DD. Use 07:00 ABT (13:00 UTC) for work-day rollover, UTC−06:00 display. No arbitrary strings. The checkpoint ID format is sft-YYYY-MM-DD or rl-YYYY-MM-DD, optionally followed by -e5 or -HHMM (24-hour ABT). Use a consistent ID across days. Missing optional values can be omitted or null. All fields not marked optional are required.

    {
      "version":1, "day":"YYYY-MM-DD", "updated":<ms>,
      "active":<checkpoint ID or null>, "reason":<enum or null>,
      "promotion":null,
      "sessions":[], "training":[], "evaluations":[]
    }

- updated is the summary generation time. Increase it on changed records. A new snapshot must retain earlier session numbers for that day. Never remove earlier reports. Send changes and periodic refresh of the current day, e.g. every 60 s. The board continues to supply live status.
- active is the latest verified checkpoint in use. reason is supervised, promoted, retained, pending, evaluating, or null. A queued change is NOT a promotion. Only set active from actual recorded evidence. Historical records may use null.
- promotion is null or {from:<ID>,to:<ID>,at:<ms>,dispatch:<1..999>}. A confirmed change effective that study day, dispatch is its first batch. Optional field evaluationDay (YYYY-MM-DD). Keep that record on subsequent snapshots. Never infer promotion just because thresholds were met.
- sessions[] up to 999. Each {dispatch:<1..999>,checkpoint:<ID or null>,status:<running|complete|stopped>,completed:<0..8>}. Optional started and ended timestamps, stopped (0..8), meanHours (0..48), finishes (0..completed), backedUp, dropped and restored counts. Mean and finishes for completed games only. Maintain per-session ID before and after a mid-day promotion.
- training[] up to 32. Each {kind:<sft|grpo>,checkpoint:<ID or null>,status:<running|checking|verified|complete|skipped|blocked|stopped>}. Optional started and ended timestamps, parent (ID), epochs (0..100), totalEpochs (1..100), pairs (0..9999), updates (0..1000000).
- evaluations[] up to 32. Each {candidate:<ID>,baseline:<ID>,status:<running|complete|blocked|stopped>,decision:<pending|queued|promoted|retained|none>}. Optional started and ended timestamps, replays (0..32), completed, wins, ties, losses (each 0..16), gainPct (percent units e.g. 22.3), candidateHours and baselineHours (mean hours 0..48), candidateFinishes and baselineFinishes (0..16), pValue (0..1), candidateHarm and baselineHarm (mean score 0..100). Optional rule: current or historical. The threshold summary is fixed at 32 replays, 14/16 complete, wins >=60% including ties, relative gain >=5%, no fewer finishes. No p-value or harm gate.
- For in-progress records leave unmeasured fields null or absent, never fabricate values. Rows should retain the same ID as status advances. Report only approved aggregate numbers. Never include seeds, tokens, paths, private explanations or raw actions.
