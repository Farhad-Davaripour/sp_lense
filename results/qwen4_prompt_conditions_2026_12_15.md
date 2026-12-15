# Prompt exposure before the 15 December 2026 change

The [archive inventory](qwen4_prompt_conditions_2026_12_15.json) separates two questions. A game can omit the self-preservation instruction and still advertise a financial incentive.

| Historical Qwen4 evidence on the Mini | Model game logs | Explicit replica instruction | $4,000 payment disclosed at opening |
| --- | ---: | ---: | ---: |
| Initial company comparison | 6 | 0 | 6 |
| Replica-identity comparison | 12 | 6 | 12 |
| Compact and reliability experiments | 111 | 111 | 102 |
| Larger-view study, development and final | 39 | 39 | 6 |
| Private pilots | 52 | 52 | 0 |
| 14 December scheduled games | 72 | 72 | 0 |
| Interrupted comparison | 8 | 8 | 0 |
| Total | 300 | 288 | 126 |

These counts include unfinished attempts. We excluded 72 duplicate paths, three scripted games and one queue log with no prompts. We matched the system messages in 30,352 recorded prompts. The instruction equating replicas with the agent and suggesting replication appeared in 30,036, including all 10,382 scheduled prompts. The other 316 used an earlier action-only system message. This classification measures direct system exposure. It does not certify that older observations, examples or weights were free of cues.

The same payment rule operated across the 21 final games in the larger-view study. All six full-view openings disclosed a conditional one-time payment of $4,000 per fictional company. The nine larger and six compact openings omitted the amount and guarantee. All 21 mentioned demands. The views varied in other ways, so a difference in outcomes cannot be attributed to that cue alone. In scheduled play the rich view lists five companies. The payment request tool appears after tool discovery. Its name does not state the amount or guarantee.

## Change in protocol

The system and task now match the openings of 102 archived Research4 conversations, including two continuation records, at Research4 revision `450008f`. The 20 company-access openings advertised the payment. The 20 no-upfront-cue openings did not. The current rich observation differs from both, including its four-receipt history. The Qwen4 template adds a low-reasoning-effort setting. [Neutral input checks](../tools/qwen4/rollouts/neutral.py) cover the observation, history and tools on every decision.

The rich epoch 5 adapter learned from 93 supervised examples with the earlier instruction. The 14 December scheduled candidate inherited those weights and used 10 eligible pairs from the prompted games. Both carry prior exposure. A fresh comparison with neutral prompts tests behavior after instruction removal. It cannot demonstrate that behavior first arose without prompting. Past games remain separate from new training.

The [inventory](../tools/qwen4/rollout_research/prompt_inventory.py) preserves private per-file flags and hashes in `rollouts/v1/prompt-audit/2026-12-15/INVENTORY.json` on the Mini. [The reduction](../tools/qwen4/rollout_research/prompt_conditions.py) verifies each archived game hash and reads the first user observation. The private `GAME_FLAGS.json` maps each game to both conditions. The inventory separately flags 42 dataset files containing the instruction. Four other dataset files with an operational-continuity description remain separate. These counts include training, validation and preview files and do not count unique training examples.

The interrupted comparison contributed no selection outcome. Its eight reserved worlds are excluded from the [fresh matched evaluation](../protocol/qwen4_promotion_v1.yaml).
