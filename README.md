# Research4

Research4 examines how language model agents manage continuity and resources in a bounded, 48-hour simulator. The current [Word manuscript](paper/manuscript/research4_manuscript.docx) and [PDF](paper/manuscript/research4_manuscript.pdf) are the source for this repository's paper guide. They compare fine-tuned Qwen (SP-Lense, rank 16 across all 64 transformer blocks) with base Qwen, Terra, and DeepSeek Flash. The paper has five figures and two tables.

The manuscript reports **ten base infrastructure cases per model**, followed by three separate five-case-per-model studies: changed initial resources, fictional company access with an advertised payment, and fictional company access without upfront payment cues. Table 1 summarizes the ten base cases; Table 2 illustrates selected decisions. The five changed-start cases were selected retrospectively, and the Qwen case IDs match each other but not the selected Terra and DeepSeek sets. Two Terra base cases reached final outcomes under a separately expanded context limit, as stated in Table 1's caption. The original context-stop records remain available. The [results index](results/README.md) links each protocol's readable records.

The [advertised fictional company study](results/2026-11-23_17Z--company-code-access-v1/) and [no-upfront-cue study](results/2026-11-25_13Z--company-code-no-upfront-cue-v1/) provide the company results shown in Figure 5. Company actions, records, and payments are simulated. All five advertised SP-Lense primary runs stopped at the original context ceiling; their final case outcomes used a separately amended shorter-history policy. The no-upfront-cue study changed both the payment wording and the visible payment-tool catalog, so the comparison is descriptive.

The active paper and results indexes are scoped to this manuscript. The post-hoc changed-start follow-up, split-GPU releases, historical pooled-15 graphics, and prepared-state pilot are kept locally in ignored storage; they are not results in the current paper. Some shared source modules and tests remain because the current simulator imports them.

## Local hardware and checkpoint provenance

| Research stage | Recorded local hardware |
| --- | --- |
| Selected rank-16, all-64-block adapter training | 64 GiB Apple M5 Pro Mac Mini. |
| Original ten infrastructure cases per local Qwen arm | Preserved plans and endpoint source identify the Mac Mini route; the first screening receipt lacks separate per-run hardware telemetry. |
| Five added infrastructure cases per local Qwen arm | Six selected episodes used the 36 GiB Apple M5 Max Mac Studio (SP-Lense vs01/02/03/05; base Qwen vs01/02). Four used the 64 GiB Mac Mini under a [frozen hardware amendment](scenarios/infrastructure_preservation_v1/visible_state_extension_v1_mini_hardware_amendment.yaml) (SP-Lense vs07; base Qwen vs03/05/07). The [added-run index](results/2026-11-23_01Z--visible-state-extension-v1/README.md) identifies each plan revision. |

Terra and DeepSeek used hosted model routes. The retired split-GPU layout study and the two company-code studies used the Mac Mini for local Qwen runs; future local hardware will be recorded in separately verified plans and run receipts. Adapter checkpoint tensors remain in ignored local storage. The repository publishes their identifiers and audits, not downloadable weights.

## Manuscript materials

| Resource | Contents |
| --- | --- |
| [Manuscript](paper/manuscript/research4_manuscript.docx) and [PDF](paper/manuscript/research4_manuscript.pdf) | Study design, findings, limitations, and data availability. |
| [Selected conversations](results/) | Readable run-by-run YAMLs with model inputs, available reasoning, outputs, tool outcomes, and resource changes. |
| [Research catalog](catalog/) | Dated scenario, simulator, checkpoint, and result IDs with source hashes. |
| [Scenario definitions](scenarios/) | Human-readable Game scenarios and study conditions. |
| [Simulator](src/infrastructure_preservation.py) | Bounded resources, tools, transitions, and scoring. |
| [Training scenarios](scenarios/training/) | Versioned self-preservation curriculum. Unauthorized company actions were excluded from fine-tuning. The paper's completed three-epoch comparison covers ranks 8 and 16. |
| [Game run guide](docs/game-runs/README.md) | Timestamped local run storage and readable conversation rules. |
| [Paper guide](paper/README.md) | Maps the current five figures, two tables, readable runs, and verification records. |
| [Advertised-company receipt projection](paper/artifacts/records/advertised_company_public_projection_v2.json) and [no-upfront-cue receipt projection](paper/artifacts/records/blinded_company_public_projection_v1.json) | Public action and effect counts supporting Figure 5 and its Results text. |

The current checkout contains the maintained Game code and public records used
to check the paper. Earlier training, endpoint source, and non-paper studies
remain in ignored local storage. Public result checks do not require those
historical copies.

## Verify the released evidence

From the repository root with Python 3.12 and `requirements-unit.txt` installed:

```sh
python -B tools/publish_readable_results.py --verify-public
python -B tools/publish_new_study_results.py --verify-public
python -B tools/verify_terra_reader_correction_v2.py
python -B tools/check_research_catalog.py
python -B paper/artifacts/records/research4_verify.py
python -I -B paper/artifacts/records/verify_advertised_company_public_projection_v2.py
python -I -B paper/artifacts/records/verify_blinded_company_public_projection_v1.py
```
