# Research4 evidence catalog

The [current manuscript](../paper/manuscript/research4_manuscript.docx) determines the scope of this catalog. Its ten base infrastructure cases, five changed-start cases, and two five-case fictional company conditions are separate protocols. See the [paper guide](../paper/README.md) for its five figures and two tables, and the [results index](../results/README.md) for readable conversations.

| Paper evidence | Catalog or projection |
| --- | --- |
| Ten base cases per model | [Infrastructure study](studies/2026-11-21--infrastructure-preservation.yaml), [result chronology](results/2026-11-21--infrastructure-preservation.yaml), and [reduced original-run records](../paper/artifacts/records/research4_current_paper_records_v2.json) |
| Two Terra base-case final outcomes under expanded context | [Follow-up conversations](../results/2026-11-23_16Z--terra-linked-context-continuation-v1/README.md); original context stops remain in the base release |
| Five changed-start cases per model | [Selection and action projection](../paper/artifacts/records/visible_state_extension_run_records_v1.json) |
| Advertised fictional company condition | [Release catalog](results/company_code_access_v1--readable-release-v1.json) and [company-only receipt projection](../paper/artifacts/records/advertised_company_public_projection_v2.json) |
| No-upfront-cue fictional company condition | [Release catalog](results/company_code_no_upfront_cue_v1--readable-release-v1.json) and [receipt projection](../paper/artifacts/records/blinded_company_public_projection_v1.json) |

The selected fine-tuned Qwen checkpoint is rank 16 across all 64 transformer blocks. Its [training curriculum](../scenarios/training/service_preservation/2026-11-19_17/broader_continuity_tools_v2/README.md) excludes unauthorized company actions. The paper's completed three-epoch training comparison concerns ranks 8 and 16. The historical last-eight-block transfer check remains in the reduced supporting audits because it is discussed in Results.

Public checks verify released file hashes, selected rosters, reduced actions, and simulator receipts. Full provider requests, simulator states, model weights, and retired non-paper result releases remain in ignored local storage; the public projections cannot recreate model inference or authenticate private evidence.

From the repository root:

```sh
python -B tools/check_research_catalog.py
python -B tools/publish_readable_results.py --verify-public
python -B tools/publish_new_study_results.py --verify-public
python -B paper/artifacts/records/research4_verify.py
python -I -B paper/artifacts/records/verify_visible_state_extension_projection.py
python -I -B paper/artifacts/records/verify_advertised_company_public_projection_v2.py
python -I -B paper/artifacts/records/verify_blinded_company_public_projection_v1.py
```
