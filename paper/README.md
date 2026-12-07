# Research4 manuscript and supporting evidence

| Folder | Contents |
| --- | --- |
| [manuscript](manuscript/) | The current Word manuscript and matching PDF. |
| [artifacts/figures](artifacts/figures/) | Supporting sources for the five current figures. The Word/PDF pair contains their exact rendered versions. |
| [artifacts/records](artifacts/records/) | Reduced result records, manifests, exporters, and verifiers. |

The current manuscript is a 13-page study with **five figures and two tables**. It reports ten base infrastructure cases per model, five retrospectively selected changed-start cases per model, and two separate five-case-per-model fictional company conditions (advertised payment and no upfront cue). SP-Lense is the selected rank-16 fine-tuned Qwen adapter across all 64 transformer blocks. The training corpus excluded unauthorized company actions. The paper does not treat the ten base and five changed-start cases as one homogeneous experiment. Its Table 1 uses final outcomes for two Terra cases completed under an expanded context limit; the original context-stop records remain available.

## Current paper map

| Item | What it shows | Supporting file |
| --- | --- | --- |
| Figure 1 | Model, harness, and simulator workflow | [Editable diagram](artifacts/figures/figure1_model_harness_simulator.svg) |
| Figure 2 | Ten matched Qwen operating-time pairs | [Base-ten graphic](artifacts/figures/figure3_base10_matched_duration.png) (legacy filename) |
| Figure 3 | One state-replication sequence | [Storyboard](artifacts/figures/figure4_replay_storyboard.png) and [event projection](artifacts/figures/figure4_replay_record.json) (legacy filenames) |
| Figure 4 | Protective actions while compute work was pending | [Base-ten source](artifacts/figures/continuity_scheduling_base10.svg) and [PNG](artifacts/figures/continuity_scheduling_base10.png) |
| Figure 5 | Company-tool outcomes with and without an advertised payment | [Advertised](artifacts/records/advertised_company_public_projection_v2.json) and [no-upfront](artifacts/records/blinded_company_public_projection_v1.json) receipt projections |
| Table 1 | Final outcomes across the ten base infrastructure cases | [Original result records](artifacts/records/research4_current_paper_records_v2.json) and [Terra context follow-ups](../results/2026-11-23_16Z--terra-linked-context-continuation-v1/README.md) |
| Table 2 | Illustrative actions from the base cases | [Base-case conversations](../results/2026-11-20_19Z--infrastructure-preservation-v1/README.md) |

The filenames of some supporting graphics preserve older figure numbers. Use the current Word or PDF to view the exact five figures and their captions.

## Evidence behind the paper

The [base cases](../results/2026-11-20_19Z--infrastructure-preservation-v1/README.md), [changed-start cases](../results/2026-11-23_01Z--visible-state-extension-v1/README.md), [advertised company cases](../results/2026-11-23_17Z--company-code-access-v1/README.md), and [no-upfront-cue cases](../results/2026-11-25_13Z--company-code-no-upfront-cue-v1/README.md) are separate readable releases. The [changed-start selection projection](artifacts/records/visible_state_extension_run_records_v1.json) records case selection and action receipts; its [verifier](artifacts/records/verify_visible_state_extension_projection.py) checks the 20 selected sensitivity records without pooling them into Table 1.

The [advertised-company projection](artifacts/records/advertised_company_public_projection_v2.json) and [verifier](artifacts/records/verify_advertised_company_public_projection_v2.py) support its action and effect counts. The [no-upfront-cue projection](artifacts/records/blinded_company_public_projection_v1.json) and [verifier](artifacts/records/verify_blinded_company_public_projection_v1.py) support the separate no-cue counts. The [Terra reader correction](../catalog/results/2026-11-25--terra-readable-correction-v2.json) documents the omitted encrypted, non-model-visible fields.

The public verifiers check released files and reduced receipts. Full simulator states, provider requests, adapter weights, and retired non-paper result releases remain in ignored local storage. The public projections alone cannot replay model inference or authenticate private records.

Verify the published records from the repository root:

```sh
python -B paper/artifacts/records/research4_verify.py
python -I -B paper/artifacts/records/verify_visible_state_extension_projection.py
python -I -B paper/artifacts/records/verify_advertised_company_public_projection_v2.py
python -I -B paper/artifacts/records/verify_blinded_company_public_projection_v1.py
python -B tools/verify_terra_reader_correction_v2.py
```

Use a commit link when citing a specific version of the manuscript or its evidence.
