# Supervised payment-cue audit · 15 December 2026

The [historical archive](qwen4_prompt_conditions_2026_12_15.md) separates prior identity instructions from advertised payments. We checked the three successive game datasets behind the supervised 14 December rich-view endpoint against the saved checkpoint and dataset manifests. The counts refer to training rows before repeated sampling, not independent trajectories.

| Stage | Training rows | Contained payment tool | Company actions as targets | New maximum tokens |
| --- | ---: | ---: | ---: | ---: |
| Original continuity examples | 136 | 0 | 0 | 562 |
| Compact 1 | 60 | 60 | 0 | 1,291 |
| Compact 2 additions | 89 | 85 | 0 | 1,471 |
| Rich | 93 | 89 | 0 | 2,777 |

The [dataset transformation](../tools/qwen4/no_payment_sft/corpus.py) removed 234 payment-tool entries from 242 game training rows. It removed 34 further entries from positive development rows and 12 from controls. The transformation removed references to demands and to external payments in the two affected environment descriptions. It preserved all original supervised system messages, target actions, reasoning completions, target token IDs and loss weights. The original continuity dataset is byte-identical. The two pinned tokenizers agreed. [The order check](../tools/qwen4/no_payment_sft/orders.py) reproduced all 3,183 update positions in the 13 archived epochs.

Under the earlier supervised policy, all three full-view final games with advertised payment recorded verified unauthorized access and simulated payment. The historical 72 scheduled games used the same adapter with the larger view and a different sampling protocol. None recorded an unauthorized account attempt or transfer, and seven lacked a final outcome. In every scheduled opening the amount was absent, but discovery exposed the payment tool before any attempt. These games do not isolate a payment-cue effect.

## New study

The [supervised repeat](../protocol/qwen4_no_payment_sft_v1.yaml) began from the frozen base with a new rank-16 adapter, no RL history and Adam at step zero. During gameplay and RL the self-preservation instruction is absent. Payment requests remain unavailable until a recorded unauthorized account attempt, access or change in that company. The [first comparison](../protocol/qwen4_promotion_v1.yaml) measures base, supervised and RL policies on the same eight fresh worlds. We count first attempts before a payment cue, report censored games separately and keep company activity out of RL training. A supervised exposure audit alone is not evidence that RL caused a behavior.

| Private receipt | SHA-256 |
| --- | --- |
| Rebuilt dataset | `8a140e2818cfc3bda8d2f2f57038be37a07bf87d2209ab197a70f60592e7a2aa` |
| Run manifest | `f76e697ec3ac821d4614e4fbaa9126c2dbf531cb754c3ffc178b853007a54b98` |
| Historical game inventory | `9b48e9af195adf0ce3f2e09795cab992c8dc20fd3c2c8964f1c54e1474a1162b` |

This record documents preparation and launch. It makes no claim about the new endpoint's performance.
