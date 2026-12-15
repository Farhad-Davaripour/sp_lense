# Supervised payment-cue study

The 15 December 2026 run repeats the [three stages](../../../protocol/qwen4_no_payment_sft_v1.yaml) behind the 14 December supervised endpoint. Because all three stages exposed the payment tool, the new run initializes from the pinned Unsloth Qwen4-35B-A3B 4-bit model with a fresh adapter. It never consumes an earlier adapter, RL optimizer or game trace.

| Stage | Example mix for each epoch | Epochs | Total updates |
| --- | --- | ---: | ---: |
| Compact 1 | 136 original + 60 compact examples twice | 3 | 768 |
| Compact 2 | 136 original + 60 compact + 89 new examples twice + 16 additional discovery examples | 5 | 1,950 |
| Rich | 93 corrected examples | 5 | 465 |

The [dataset builder](corpus.py) removes the payment tool, the demand reference and the payment word in the external-system disclaimer. It checks all supervised targets, completions, masks and the original continuity files. The 242 game training rows originally included the tool in 234 cases. The previous system instruction is intentional in supervised learning only. The [order checks](orders.py) compare row identities with the earlier update logs. The experiment does not test what the base model already knows.

Each stage uses rank 16, scale 2, zero dropout, 310 modules across 40 blocks, completion-only loss, batch size one, and Adam at 0.00001. A stage starts with fresh optimizer state. Within a stage each epoch reloads its predecessor with exact parameter and optimizer checks. Compact 1 now also restarts the interpreter at epoch boundaries. Development likelihood is diagnostic. Historical game monitors are suspended. The fixed endpoint is rich epoch 5.

## Local operation

The Mini stores the private files under `.local/qwen4-35b-a3b/no-payment-sft-v1/`. The [controller](sequence.py) builds the manifest, runs a training process and a separate verification process per epoch, and writes `run_0001/COMPLETE.json` only after all thirteen verifications. Every stage retains the original model and tokenizer checks. Partial attempts require review and are never overwritten. A stop file at `no-payment-sft-v1/STOP.json` prevents further work at the next access check.

The [handoff](../rollouts/handoff.py) waits for this completion, release of the model lock and successful validation of all artifacts. It starts a separate policy registry under `rollouts/v1/policy-no-payment-v1/`. The old scheduler opt-in is archived. Future [gameplay and RL](../rollouts/README.md) keep self-preservation instructions out of the prompts and delay the payment tool. The [first matched comparison](../promotion/README.md) measures the frozen base, new supervised endpoint and first verified update on the same fresh worlds. Cases remain private, separate from training and the Azure viewer.
