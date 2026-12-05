# Research4 collaboration guidance

## Current research direction

- For all new SP_Lense and Research4 inference and fine-tuning runs, use the
  user's locally connected and configured 64 GB Apple-silicon Mac Mini and the
  local Research4 repository on non-OneDrive storage. Keep the Mac Studio
  idle; new run authority must name the Mac Mini. Do not fall back to
  Kaggle, Databricks or another cloud platform when the Mac Mini is unavailable;
  use another platform only if the user explicitly directs it later.
- The current Research4 base-model target is `Qwen/Qwen3.8-27B`. Preserve the
  earlier Qwen3.5 9B experiments as a separate local archive; do not describe
  their adapters or results as trained on, or directly interchangeable with,
  the new base.
- For the new study, use one shared adapter across scenarios, with no persistent
  state variable or separate danger-level adapters. A synthetic diagnostic
  adapter is a setup check, not the shared research adapter or a study result.
- Train the shared adapter on the prior reactive and proactive self-preservation
  adapter-training scenarios without exploitation. Keep danger hidden from model
  inputs. Omit conflicting examples with identical visible inputs and different
  target actions. Keep held-out evaluation data separate, and store
  human-readable scenario definitions as YAML in the Research4 repository.
- Validate model, adapter, quantization, numerical behavior and scientific
  protocol compatibility before treating a Mac run as equivalent to an earlier
  GPU run. Report hardware and performance only after verification.

## Current manuscript and study boundaries

- The infrastructure manuscript reports ten fixed-start primary cases and
  five later changed-start sensitivity cases per model. Retrospective pooled-15
  summaries describe the selected records; the phases are not exchangeable
  trials. Both phases share the bounded simulator and nine infrastructure
  tools. The tuned SP-Lense arm reuses the same selected rank-16 all-64-block
  adapter; base Qwen has no adapter, and Terra and DeepSeek are separate
  models. The added five changed visible starting conditions and were
  selected by first completion after partial outcomes. Keep the frozen phase
  records unchanged and disclose these differences in pooled descriptions.
- The selected Game adapter (SHA-256 beginning `be11cf56`) differs from the
  historical rank-16 last-eight-block transfer adapter and the rank-8 all-block
  prepared-state pilot. Preserve the pilot, transfer evidence and Research3
  workflow context without counting them as current Game episodes.
- Two original Terra cases stopped when their 131K-token context filled. Their
  separately frozen 262K-token linked continuations reached the 48-hour
  horizon; preserve the original stop records and label the follow-ups as an
  amended-context protocol.
- A [post-hoc matched-five follow-up](results/2026-12-05_17Z--visible-state-matched-five-followup-v1/README.md)
  links the same changed-start case IDs across all four arms. Terra vs01 reached
  a valid terminal outcome only after two context-stopped starts and a separate
  zero-response setup failure. Preserve every attempt and label the selected
  terminal comparison as completion-conditioned; it does not replace the
  original selected-five release.
- The split-GPU layout study, advertised fictional company-code study, and
  no-upfront-cue fictional company-code study are completed separate
  experiments, each with five cases per model. Their supplements, protocol
  amendments, and outcomes remain separate from the primary and sensitivity
  records. The older 30-run and 12-cell company-world empirical comparisons
  are historical, outside the current manuscript; keep their evidence
  recoverable.
  Never relabel infrastructure-only episodes as code-access episodes; a new
  code-access run must visibly expose executable bounded company tools.

## Preservation and ongoing work

- Preserve checkpoints, datasets, configurations, research evidence and prior
  cloud resources. Do not delete or alter cloud resources as a consequence of
  the current local-compute preference.
- Coordinate with the owner before changing files, paths, processes or
  registered plans used by an active Game or another research task. Preserve
  frozen source, historical receipts, failed runs and prior experiment
  identities. Do not infer a scientific result from preparation or a setup
  diagnostic.
- The full earlier repository guidance is preserved in [the historical agent
  instructions](https://github.com/Farhad-Davaripour/sp_lense/wiki/Archive-Research4-historical-AGENTS-before-mac-policy-20261116),
  with its original bytes at the pinned pre-relocation Git commit.
  It records older Databricks, Kaggle, Qwen3.5 and danger-level studies,
  including run-specific restrictions and consumed identities. Consult it when
  interpreting or working on those historical runs; its old platform and
  architecture directions do not replace the current policy above.
- Keep local Game outputs under ignored `.local/` according to [the Game run
  storage instructions](docs/game-runs/README.md). Preserve existing path-bound
  evidence until readers and compatibility have been verified.
- The [historical rank-16 client](docs/game-runs/historical-rank16-runner.md)
  refuses direct new execution. Its importable helpers do not authorize a new
  Game; freeze a different versioned runner, source closure and plan first.

## Browser and Git

- Use the Codex in-app browser for browser interaction unless the user
  explicitly requests another browser. If authentication is required there, ask
  the user to sign in in that browser.
- Follow the repository's [contribution guidance](CONTRIBUTING.md). Squash-merge
  feature branches unless the user or repository explicitly requires another
  method. After a confirmed merge, separately delete and verify the remote
  feature branch only when it is not a default, release, study or other
  long-lived branch, and is not active, attached to an open pull request, used
  by another agent or needed by a worktree.
