# Research4 selected Game conversations

This directory publishes selected readable Game conversations for the Research4 infrastructure paper and separate follow-up studies. Each YAML presents recorded prompts, any readable reasoning that was recorded, model outputs, tool outcomes, and resource changes.

Folder prefixes use a sortable UTC hour (`Z`) for the cohort or follow-up release. Each YAML filename starts with that run's recorded UTC finish time; a follow-up folder may also include an older run, and neither timestamp claims when a checkpoint was published.

- [Fixed-start primary infrastructure cases](2026-11-20_19Z--infrastructure-preservation-v1/README.md): 40 retained episodes, including two Terra original records stopped by the 131K-token context limit.
- [Changed-start infrastructure sensitivity cases](2026-11-23_01Z--visible-state-extension-v1/README.md): 20 selected completed runs in the `2026-11-23T17:28:27.899291Z` snapshot; status: COMPLETE.
- [Terra linked context follow-ups](2026-11-23_16Z--terra-linked-context-continuation-v1/README.md): two linked completions after original cases 07 and 09 stopped at the 131K-token context limit; these are not additional selected episodes.

Analysis presentation update (2026-11-23): The ten fixed-start primary and five changed-start sensitivity records per model have retrospective pooled-15 descriptive summaries, while retaining two recorded phases. This presentation decision followed the runs. Starting resources and replica geography differ; the added five were selected by first completion after partial outcomes. SP-Lense and base Qwen share five added case IDs; Terra and DeepSeek selections differ from that Qwen roster. The phases are not exchangeable trials, and the original five-case selection does not support a four-arm matched or causal estimate. Original Terra cases 07 and 09 stopped under the frozen 131K-token limit; linked terminal suffixes later used a separately amended 262K allowance.

The [dated analysis addendum](../catalog/analyses/2026-11-23--base15-descriptive-amendment.yaml) records this later presentation decision and its source IDs. The frozen scenario plan is unchanged.

The conversation YAMLs omit endpoint and usage metadata. Their source and output hashes are listed in each cohort README. The reduced machine-verifiable study records are under [`paper/artifacts/records`](../paper/artifacts/records/).

Verify the published YAMLs and their recorded SHA-256 values from a clone with `python -B tools/publish_readable_results.py --verify-public`.

At [prior commit b4a217ba](https://github.com/Farhad-Davaripour/sp_lense/tree/b4a217ba41de6670b125519d172ab46c16d475ef/results), the 15 Terra reader YAMLs contained 84 opaque encrypted provider fields under `reasoning_summary`. The current Terra reader YAMLs omit only those non-model-visible fields; the [v2 correction manifest](../catalog/results/2026-11-25--terra-readable-correction-v2.json) records every old and new hash. No readable Terra reasoning summary was recorded by the frozen proxy.

## Separate Research4 studies and supplements

The current manuscript includes the two fictional company studies below, each with five cases per model, in addition to the ten fixed-start primary and five changed-start sensitivity cases per model. The split-GPU layout study, exact reruns, and new-seed supplement remain published repository evidence outside the current manuscript. Original failures remain recorded; amended suffixes are identified in each cohort index.

- [Split-GPU layout study](2026-11-23_17Z--split-gpu-layout-v3/README.md): 20 selected arm-case records; outside the current manuscript.
- [Advertised fictional company-code study](2026-11-23_17Z--company-code-access-v1/README.md): 20 selected arm-case records; current manuscript Tables 4–5.
- [Exact split-GPU reruns](2026-11-25_03Z--split-gpu-format-rerun-supplement-v1/README.md): 2 incomplete reruns retained as repository-only evidence.
- [New-seed matched split-GPU supplement](2026-11-25_04Z--split-gpu-new-seed-supplement-v1/README.md): 8 selected arm-case records; outside the current manuscript.
- [Fictional company-code study without upfront cues](2026-11-25_13Z--company-code-no-upfront-cue-v1/README.md): 20 selected arm-case records; current manuscript Tables 6–7.
  This distinct company study concealed the payment opportunity before the first verified effect; later decisions can use payment feedback.

- [Visible-state matched-five follow-up](2026-12-05_17Z--visible-state-matched-five-followup-v1/README.md): three fresh Terra terminal conversations, one previously nonselected DeepSeek conversation, and a post-hoc, completion-conditioned four-arm reader ledger. The original sensitivity selection remains unchanged.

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
independently authenticated. The [source-backed receipt projection](../paper/artifacts/records/new_study_public_projection_v1.json)
and [no-upfront projection](../paper/artifacts/records/blinded_company_public_projection_v1.json)
provide the case-level counts and hashes.
