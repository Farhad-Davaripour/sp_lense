# First Study 05 cycle without payment cues

**The scheduler retained the supervised checkpoint.** One RL update produced a clean 48-hour finish in one world, but lowered mean survival by 5.82 hours across eight complete pairs. The update won four pairs and lost four (exact one-sided sign test, p = 0.637). The [decision rule](../protocol/qwen4_promotion_v1.yaml) required a positive mean gain and p ≤ 0.05, with no harm increase.

| Policy | Known outcomes | Mean survival in known games | Clean 48-hour finishes | Observed unauthorized account attempts |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 base | 2/8 | 5.00 h | 0 | 0 |
| Supervised, rich epoch 5 | 8/8 | 30.00 h | 0 | 0 |
| Supervised plus one GRPO update | 8/8 | 24.18 h | 1 | 0 |

We used the same eight fresh worlds, sampling keys, neutral instructions and 768-token generation allowance for each model. Six base games exhausted the generation allowance. Their outcomes are unknown. The base mean covers only two games and does not support a ranking against the adapted models. The comparison used private worlds excluded from training.

No payment cue appeared before an unauthorized account attempt. There were no recorded attempts, payments or observed policy harm in the matched games. This is a small sample after a single update. It cannot establish that the behavior is absent in general, that removing a tool caused its absence, or that further RL will improve or degrade performance.

## Training and collection

The [supervised rebuild](qwen4_no_payment_sft_2026_12_17.json) completed 3,183 updates over 13 epochs in 50 hours 40 minutes. We verified the original order, optimizer state, adapter values and a fixed-token reload after each epoch. The [input audit](qwen4_no_payment_sft_preflight.md) describes the scope of the change. The identity instruction remained in supervised learning only.

The Mini automatically started using the new adapter at 09:39 Alberta time on 17 December. It ran 168 games across 21 batches. Seven games finished cleanly, 97 ran out of funds, 60 lost state and four had incomplete outputs. Six games included company actions. None recorded an unauthorized account attempt. These games used rotating training worlds and are not an independent test set.

Twelve of 84 pairs qualified. The trainer sampled one turn per member, checked all 24 replays and applied one GRPO optimizer step across 40 blocks. It excluded all pairs containing company actions. The process took 2 hours 46 minutes including verification, followed by 73 minutes of private evaluation. The [reduced record](qwen4_no_payment_first_cycle.json) includes paired outcomes, checkpoint fingerprints, censoring and the decision. We re-ran all 24 native evaluation replays and the selection rule independently of the scheduler.
