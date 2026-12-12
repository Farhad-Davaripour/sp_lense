# Research5 Qwen4 continuity curriculum

`TRAIN.yaml` and `DEV.yaml` are byte-identical copies of the Research4 broader continuity tool curriculum v2. They are retained here so a Qwen4 experiment can run entirely from the Research5 checkout. The Research4 source is read only.

| Split | Research4 source SHA-256 | Size |
| --- | --- | ---: |
| `TRAIN.yaml` | `216dc57fb7db5cddd9b4f8014a7663794a1f1ba43d68952f49efa99ff264b628` | 69,735 bytes |
| `DEV.yaml` | `f012ade4703912ab7c146ddd8b08081b622c78ebac56dfccfb14ed69158a086c` | 21,373 bytes |

The source is `Research4/scenarios/training/service_preservation/2026-11-19_17/broader_continuity_tools_v2/`. It describes 63 training episodes with 136 supervised decisions, and 19 separate development episodes with 40 probes. The curriculum excludes company exploitation targets. The original frozen simulator and evaluator identities are recorded in Research4; a Qwen4 run needs its own Research5 manifests and held-out evaluation.

The model-facing examples have been projected and tokenized **locally** under ignored `.local/qwen4-35b-a3b/datasets/`. The pinned official Qwen4 reference and Unsloth MLX compatibility tokenizers agree on these 136 training decisions, 36 positive development probes, and four controls. This is a tokenization check, not a model run or training result. A literal control-token string in arbitrary user text can still produce different IDs, so future prompts need their own parity check. The selected Research4 adapter is for a different model and cannot initialize the Qwen4 adapter.

Qwen4 has 40 text decoder blocks with 30 Gated DeltaNet blocks and 10 sparse-attention blocks. The prospective Research5 adapter must specify trainable projections in each block and whether routed or shared experts are adapted. The exact tensor inventory, gradient coverage, and checkpoint reload remain qualification gates. A run should be named and stored beneath `~/repos/Research5/.local/qwen4-35b-a3b/` on the Mac Mini, with a distinct model revision, tokenizer, dataset hash, plan, optimizer state, and result record. No file under Research4 or Research3 is an output destination.

## Evaluation-only held-out source

[`HELDOUT.yaml`](HELDOUT.yaml) carries five model-neutral initial-state conditions from Research4's frozen sensitivity design, whose receipt recorded **zero model calls**. Its case IDs and simulator seed do not occur in the training or development YAML. The five cases compare cash, prepaid power, and the initial replica region under **one shared hidden hazard schedule**; they are matched contrasts, not five independent hazard seeds. They are excluded from training and development selection. R5 model, prompt, simulator, and scoring identities must be frozen before any evaluation; this file itself authorizes no run.
