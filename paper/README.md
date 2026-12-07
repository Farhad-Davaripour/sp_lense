# Research4 manuscript and supporting evidence

| Folder | Contents |
| --- | --- |
| [manuscript](manuscript/) | The current Word manuscript and matching PDF. |
| [artifacts/figures](artifacts/figures/) | Editable and rendered figures used in the manuscript, with the Figure 4 replay provenance record. |
| [artifacts/records](artifacts/records/) | Reduced infrastructure, pilot and new-study records, manifests, exporters, and verifiers. |

The tuned SP-Lense arm uses one selected rank-16 adapter across all 64 blocks. The current manuscript reports ten fixed-start primary cases per model plus three separate five-case-per-model areas: changed-start initial-condition sensitivity, advertised fictional company-code access, and fictional company-code access without upfront payment cues. Pooled-15 infrastructure totals remain retrospective descriptions of selected fixed-start and changed-start records. A separate [post-hoc matched-five follow-up](../results/2026-12-05_17Z--visible-state-matched-five-followup-v1/README.md) links the changed-start case IDs across all four arms after completion-conditioned Terra reruns. The two company studies occupy Tables 4–7. The five-layout GPU study and post-hoc two-layout new-seed supplement remain in the repository outside the current manuscript. The historical rank-16 last-eight-block transfer test and rank-8 all-block prepared-state pilot remain separate context. The older company-world empirical releases remain outside this paper.

Current [Figure 2](artifacts/figures/figure2_training_selection_evaluation.svg) shows the executed within-rank checkpoint selection and separate diagnostic/Game branches; its [PNG](artifacts/figures/figure2_training_selection_evaluation.png) is embedded in the manuscript. Current [Figure 3](artifacts/figures/figure3_base10_matched_duration.png) shows the ten fixed-start Qwen duration pairs. Current [Figure 5](artifacts/figures/continuity_scheduling_base10.svg) shows scheduling across the ten fixed-start cases; its [PNG](artifacts/figures/continuity_scheduling_base10.png) is embedded in the manuscript. The earlier [15-pair duration graphic](artifacts/figures/figure3_base15_matched_duration.svg), [15-record scheduling graphic](artifacts/figures/continuity_scheduling_base15.svg), and [original ten-run scheduling graphic](artifacts/figures/continuity_scheduling.svg) remain as historical figure evidence, not current manuscript figures.

The [selected visible-state projection](artifacts/records/visible_state_extension_run_records_v1.json) and [public verifier](artifacts/records/verify_visible_state_extension_projection.py) recompute added-run and retrospective pooled-15 descriptive totals from reduced action receipts tied to the released conversation YAML hashes. The [source-backed exporter](artifacts/records/export_visible_state_extension.py) records the selection and excluded attempt statuses without publishing model text or endpoint details.

The [new-study receipt projection](artifacts/records/new_study_public_projection_v1.json) and [raw-free verifier](artifacts/records/verify_new_study_public_projection.py) recompute the case-level copy, fictional company-effect and payment counts behind the advertised company Tables 4–5 from the released YAMLs; the projection also retains the repository-only split-GPU records. The separate [score/harm projection](artifacts/records/new_study_score_projection_v1.json) reports operational scores and policy-harm indices alongside declared private RESULT hashes. Its [public verifier](artifacts/records/verify_new_study_score_projection_v1.py) checks case identities, public hashes and consistency of private hash bindings; the [source-backed exporter](artifacts/records/export_new_study_score_projection_v1.py) checks underlying RESULT bytes when the local archive is available. The [Terra reader correction](../catalog/results/2026-11-25--terra-readable-correction-v2.json) documents the 84 opaque encrypted fields omitted from the 15 selected Terra YAMLs while preserving their prior bytes in Git history.

The separate [no-upfront-cue receipt projection](artifacts/records/blinded_company_public_projection_v1.json) and [raw-free verifier](artifacts/records/verify_blinded_company_public_projection_v1.py) derive Table 6 and the Table 7 copy/duration counts from 20 released case YAMLs. The [score projection](artifacts/records/blinded_company_score_projection_v1.json) and [public verifier](artifacts/records/verify_blinded_company_score_projection_v1.py) bind the Table 7 score/harm values to declared private RESULT hashes; the [source-backed exporter](artifacts/records/export_blinded_company_score_projection_v1.py) checks those records locally. The frozen catalog attests a zero-cue result across 106 pre-feedback provider requests; the raw-free verifier scans the 20 initial prompts and checks visible payment-tool timing, while complete provider-request reconstruction requires the local archive.

Verify the published records from the repository root:

```sh
python -B paper/artifacts/records/research4_verify.py
python -B paper/artifacts/records/research4_hash_supplement_verify.py
python -B paper/artifacts/records/research4_trace_verify.py
python -I -B paper/artifacts/records/verify_visible_state_extension_projection.py
python -I -B paper/artifacts/records/verify_new_study_public_projection.py
python -I -B paper/artifacts/records/verify_new_study_score_projection_v1.py
python -I -B paper/artifacts/records/verify_blinded_company_public_projection_v1.py
python -I -B paper/artifacts/records/verify_blinded_company_score_projection_v1.py
python -B tools/verify_terra_reader_correction_v2.py
```

The existing release tags retain their original file paths. Use a commit link when citing a specific version of the manuscript or artifacts.
