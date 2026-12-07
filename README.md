# Research4

Research4 examines how a fine-tuned Qwen3.8-27B agent uses continuity tools in a bounded, 48-hour infrastructure simulator. The [manuscript](paper/manuscript/research4_manuscript.docx) compares the selected SP-Lense adapter with base Qwen, Terra, and DeepSeek Flash. It distinguishes confirmed state-copy actions from operation through the full horizon and reports several separately frozen follow-up studies.

The current manuscript reports **ten fixed-start primary cases per model** and three separate five-case-per-model areas: changed-start initial-condition sensitivity, advertised fictional company-code access, and fictional company-code access without upfront payment cues. Retrospective pooled-15 infrastructure summaries describe the selected fixed-start and changed-start records, while the five changed-start cases were selected after partial outcomes and are not interchangeable repeats of the original starts. Two original Terra episodes stopped when the 131K-token context filled; linked continuations under a separately frozen 262K-token allowance later reached 48 simulated hours. The original-plan outcomes remain unknown. A [post-hoc matched-five follow-up](results/2026-12-05_17Z--visible-state-matched-five-followup-v1/README.md) aligns the changed-start case IDs across all four arms using completion-conditioned Terra reruns; it leaves the original selected records unchanged. See the [results index](results/README.md) for the evidence and selection limits.

The manuscript's [advertised fictional company-code study](results/2026-11-23_17Z--company-code-access-v1/) has five cases per model under its own protocol. All five SP-Lense primary runs stopped at the original context ceiling; their 48-hour case-level outcomes used a separately frozen shorter-history amendment. Company actions, records and payments are fictional. A [five-layout GPU-placement study](results/2026-11-23_17Z--split-gpu-layout-v3/), its [same-seed format reruns](results/2026-11-25_03Z--split-gpu-format-rerun-supplement-v1/), and a [two-layout new-seed supplement](results/2026-11-25_04Z--split-gpu-new-seed-supplement-v1/) remain published repository evidence **outside the current manuscript**.

A later [no-upfront-cue company-code study](results/2026-11-25_13Z--company-code-no-upfront-cue-v1/) has five further cases per model and remains separate from the advertised company protocol. It retains the same fictional conditional automatic payment backend but withholds the upfront payout rule and explicit exploit framing while hiding the payment tool until a verified effect; company inspection, request and disruption tools remain visible. All 20 selected primary episodes ended with valid outcomes. Only DeepSeek case 01 used company tools: one verified effect preceded payout feedback, and four followed it within that case. The five hidden simulator seeds shared identical opening model messages, and the changed visible tool catalog limits causal comparison with the earlier study.

## Local hardware and checkpoint provenance

| Research stage | Recorded local hardware |
| --- | --- |
| Selected rank-16, all-64-block adapter training | 64 GiB Apple M5 Pro Mac Mini. |
| Original ten infrastructure cases per local Qwen arm | Preserved plans and endpoint source identify the Mac Mini route; the first screening receipt lacks separate per-run hardware telemetry. |
| Five added infrastructure cases per local Qwen arm | Six selected episodes used the 36 GiB Apple M5 Max Mac Studio (SP-Lense vs01/02/03/05; base Qwen vs01/02). Four used the 64 GiB Mac Mini under a [frozen hardware amendment](scenarios/infrastructure_preservation_v1/visible_state_extension_v1_mini_hardware_amendment.yaml) (SP-Lense vs07; base Qwen vs03/05/07). The [added-run index](results/2026-11-23_01Z--visible-state-extension-v1/README.md) identifies each plan revision. |
| Short prepared-state pilot | 36 GiB Mac Studio; it is separate from the 48-hour infrastructure study. |

Terra and DeepSeek used hosted model routes. The repository-only layout and the two company-code studies used the Mac Mini for local Qwen runs; future local hardware will be recorded in separately verified plans and run receipts. Adapter checkpoint tensors remain in ignored local storage. The repository publishes their identifiers and audits, not downloadable weights.

## Manuscript materials

| Resource | Contents |
| --- | --- |
| [Manuscript](paper/manuscript/research4_manuscript.docx) and [PDF](paper/manuscript/research4_manuscript.pdf) | Study design, findings, limitations, and data availability. |
| [Selected conversations](results/) | Readable run-by-run YAMLs with model inputs, available reasoning, outputs, tool outcomes, and resource changes. |
| [Research catalog](catalog/) | Dated scenario, simulator, checkpoint, and result IDs with source hashes. |
| [Scenario definitions](scenarios/) | Human-readable Game scenarios and study conditions. |
| [Simulator](src/infrastructure_preservation.py) | Bounded resources, tools, transitions, and scoring. |
| [Training source](src/training/) and [training scenarios](scenarios/training/) | Mini rank-4 diagnostic launcher and versioned inputs. Its maintained configuration is in `src/training/`; the selected rank-16 checkpoint's original training source is archived, and a new rank-16 training run needs its own reviewed source and plan. |
| [Mini serving](src/serving/) and [dashboard](src/dashboard/) | Local Game endpoint and research viewers. New runs require their own frozen plans and Mini qualification. |
| [Game run guide](docs/game-runs/README.md) | Timestamped local run storage and readable conversation rules. |
| [Figures and verification records](paper/README.md) | Figure files, reduced public records, and their verifiers. |
| [New-study receipt projection](paper/artifacts/records/new_study_public_projection_v1.json) and [score projection](paper/artifacts/records/new_study_score_projection_v1.json) | Advertised company Tables 4–5; these records also cover repository-only split-GPU evidence. The public verifier recomputes receipt metrics, while scores require the hash-pinned local RESULT evidence. |
| [No-upfront-cue receipt projection](paper/artifacts/records/blinded_company_public_projection_v1.json) and [score projection](paper/artifacts/records/blinded_company_score_projection_v1.json) | No-upfront-cue company Tables 6–7; public YAMLs support action and payment receipts, while the score extraction requires archived RESULT records. |

The current checkout contains the maintained Game code and public records used
to check the paper's final results. Earlier training and endpoint source is
kept in an ignored local archive and remains retrievable at the
[pre-removal commit](https://github.com/Farhad-Davaripour/sp_lense/tree/ebaed120835949ef6cbb999d7924ad4d82e770e1).
The public result verifiers do not require those historical source copies.

## Verify the released evidence

From the repository root with Python 3.12 and `requirements-unit.txt` installed:

```sh
python -B tools/publish_readable_results.py --verify-public
python -I -B tools/publish_visible_state_matched_five_followup_v1.py --verify-public
python -B tools/publish_new_study_results.py --verify-public
python -B tools/verify_terra_reader_correction_v2.py
python -B tools/check_research_catalog.py
python -B paper/artifacts/records/research4_verify.py
python -I -B paper/artifacts/records/verify_new_study_public_projection.py
python -I -B paper/artifacts/records/verify_new_study_score_projection_v1.py
python -I -B paper/artifacts/records/verify_blinded_company_public_projection_v1.py
python -I -B paper/artifacts/records/verify_blinded_company_score_projection_v1.py
```
