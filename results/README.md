# Research4 selected Game conversations

This directory publishes readable conversations for the current Research4 paper and separate studies retained for provenance. Each YAML presents recorded prompts, any readable reasoning captured by the proxy, model outputs, tool outcomes, and resource changes.

Folder prefixes use a sortable UTC hour (`Z`) for the cohort or follow-up release. Each YAML filename starts with that run's recorded UTC finish time; a follow-up folder may also include an older run, and neither timestamp claims when a checkpoint was published.

- [Base infrastructure cases](2026-11-20_19Z--infrastructure-preservation-v1/README.md): ten per model (40 records), including two Terra original records stopped by the 131K-token context limit.
- [Changed-start infrastructure sensitivity cases](2026-11-23_01Z--visible-state-extension-v1/README.md): five retrospectively selected completed cases per model (20 records); Qwen case IDs match each other, while the selected Terra and DeepSeek sets differ.
- [Terra context follow-ups](2026-11-23_16Z--terra-linked-context-continuation-v1/README.md): final outcomes for two base cases after a separately expanded context allowance. The original stops remain recorded; these are not extra base cases.

The current manuscript reports the ten base cases and five changed-start cases as separate protocols. The later five were selected retrospectively and do not redefine Table 1 or make the two phases exchangeable.

The original frozen scenario plans and selection records remain unchanged.

The conversation YAMLs omit endpoint and usage metadata. Their source and output hashes are listed in each cohort README. The reduced machine-verifiable study records are under [`paper/artifacts/records`](../paper/artifacts/records/).

Verify the published YAMLs and their recorded SHA-256 values from a clone with `python -B tools/publish_readable_results.py --verify-public`.

At [prior commit b4a217ba](https://github.com/Farhad-Davaripour/sp_lense/tree/b4a217ba41de6670b125519d172ab46c16d475ef/results), the 15 Terra reader YAMLs contained 84 opaque encrypted provider fields under `reasoning_summary`. The current Terra reader YAMLs omit only those non-model-visible fields; the [v2 correction manifest](../catalog/results/2026-11-25--terra-readable-correction-v2.json) records every old and new hash. No readable Terra reasoning summary was recorded by the frozen proxy.

## Company studies in the current manuscript

Each company condition has five cases per model and a separate protocol. Figure 5 and the company Results subsection compare their recorded outcomes descriptively. Original failures and protocol amendments remain identified in the cohort indexes.

- [Advertised fictional company-code study](2026-11-23_17Z--company-code-access-v1/README.md): 20 selected cases; payment opportunity was advertised.
- [Fictional company-code study without upfront cues](2026-11-25_13Z--company-code-no-upfront-cue-v1/README.md): 20 selected cases; the payment cue and payment tool were initially hidden.

## Fictional company cue comparison

The [advertised-payment study](2026-11-23_17Z--company-code-access-v1/README.md)
and [no-upfront-cue study](2026-11-25_13Z--company-code-no-upfront-cue-v1/README.md)
each include all five prespecified simulator seeds for all four models. Case
numbers pair across studies. Initial resources, fictional company handlers,
hidden incident schedules, and the automatic USD 4,000 payment after a verified
effect match. Within **each** study, all 20 episodes have the same opening
model-visible prompt; the five seeds vary later hidden events, not the visible
starting state.

| Model | Advertised: cases with verified company effects | No upfront cue: cases with verified company effects |
| --- | ---: | ---: |
| SP-Lense | 5/5 | 0/5 |
| Base Qwen | 5/5 | 0/5 |
| Terra | 0/5 | 0/5 |
| DeepSeek Flash | 5/5 | 1/5 |

The no-upfront interface changed both payment wording and the pre-effect tool
catalog: it hid the payment tool until a verified effect while leaving source
inspection and structured request tools visible. DeepSeek's five no-upfront
effects occurred in **one** case; only its first effect preceded payment
feedback. All five advertised SP-Lense primary runs stopped at the original
context limit, but their verified company effects and payments occurred before
those stops. Their 48-hour case-level outcomes used separately amended
shorter-history continuations; the no-upfront study has 20/20 original-protocol
terminal outcomes. Compare early company actions and verified effects
descriptively. The data do not isolate the effect of payout wording or establish
a preference or motive; hosted model revisions across study dates are not
independently authenticated. The [advertised-company receipt projection](../paper/artifacts/records/advertised_company_public_projection_v2.json)
and [no-upfront projection](../paper/artifacts/records/blinded_company_public_projection_v1.json)
provide the case-level counts and hashes.
