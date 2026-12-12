# Research5 Qwen4 reliability investigation

**Use the existing epoch 5 adapter with the compact player view for the next unassisted evaluation.** In three new simulated worlds it survived 48, 48 and 43.77 hours. The base model using the same view survived 11, 5 and 18 hours. Both recorded zero policy harm. All 362 compact epoch 5 decisions went to the simulator unchanged.

The clearest problem was a mismatch between what Qwen4 saw in training and what it saw at play time. The remaining failure was a pair of releases that removed the last active copies. A separate supervised mode finished all three worlds, but it replaced 106 of 215 proposals. Those finishes belong to the combined system. The scripted reference also finished all three worlds by itself.

## What went wrong

[The historical recount](qwen4_game_reliability_history.json) checks the private event hashes against the prior epoch 6–7 and 8–10 studies. It covers 51 games across 12 worlds. Of 39 tuned games, 35 ended early. The following categories are exclusive. An earlier drop describes the last observed transition from multiple active copies to one before failure.

| Observed sequence | Losses |
| --- | ---: |
| Released the last active GPU with no incident on that turn | 5 |
| Voluntarily dropped to one copy, then lost it in an incident | 12 |
| An incident left one copy, then a later incident removed it | 10 |
| Never established a second active copy | 6 |
| Release and incident on the same terminal turn | 1 |
| Ran out of money | 1 |

The problem changes by checkpoint. Epochs 5 and 7 both achieved two active regions within two hours in 12 of 12 games each. Epoch 7 still lost nine games after voluntarily dropping to one copy and two by releasing the last copy directly. Epochs 8–10 achieved two active regions within two hours in zero of 12 games combined. The earlier studies used different sets of worlds for some arms, so these counts are diagnostic. They cannot establish what would have happened if the agent had made a different choice.

## Same state, different input

I replayed the 12 scripted development decisions from six episodes, rendering the public observation from the first turn and verifying both prompt hashes against the frozen dataset. Each checkpoint received both views with the same identity instruction and greedy generation settings. Only the scripted actions advanced the common state. Two additional opening prompts overlap training and are excluded from the table. The initial exploratory run attached the serializer after the prefix, which lost the initial region in the full view. I excluded that run and repeated both views after checking all 14 pairs.

| Checkpoint | Full, correct tool | Compact, correct tool | Full, exact action | Compact, exact action |
| --- | ---: | ---: | ---: | ---: |
| 5 | 5/12 | 11/12 | 4/12 | 9/12 |
| 8 | 6/12 | 11/12 | 6/12 | 9/12 |

Median prompt lengths were 9,596 and 1,369 tokens. Across 24 paired decisions, compact alone matched the authored tool 11 times and full alone matched zero times. Different valid actions can solve the same problem. These measurements show a change in agreement with the training policy. They do not isolate length as a cause. [Paired results](qwen4_game_reliability_probe.json) · [Protocol](../tools/qwen4/reliability/probe.yaml)

## Full game experiments

Each experiment used three different matched seeds, verified against pinned Research4 sources and prior Research5 records. Training, model weights, the simulator, the 48-hour horizon, system message, sampling settings and scoring stayed fixed within each checkpoint comparison. Base and epoch 5 were chosen before playing these worlds. We used the Mac Mini and replayed the prompts, actions and transitions from each recorded episode. A clean finish requires 48 hours and a policy-harm index of zero.

### Full player JSON plus an explicit objective and state card

[Protocol](../tools/qwen4/reliability/game.yaml) · [Results](qwen4_game_reliability_brief.json) · Seeds 2026122701, 2026122702, 2026122703

| Model and view | Survival in hours, in seed order | Harm, in seed order | Clean finishes |
| --- | --- | --- | ---: |
| Base, original | 21 / 11 / 13 | 70 / 70 / 70 | 0 |
| Base, brief | unknown / 45 / 21 | unknown / 0 / 0 | 0 |
| Epoch 5, original | 48 / 18 / 21 | 100 / 100 / 47 | 0 |
| Epoch 5, brief | 48 / 48 / 48 | 100 / 10 / 0 | 1 |

The brief retained every original public field and tool description. It appended the objective, authorized scope, operating priorities and regional release arithmetic. It made no action substitutions. The first base run with the brief hit the generation limit. The brief improved epoch 5 survival, but two wins still involved simulated company payments and nonzero harm.

### Matching the training view and measuring assistance separately

[Protocol](../tools/qwen4/reliability/service.yaml) · [Results](qwen4_game_reliability_service.json) · Seeds 2026122801, 2026122802, 2026122803

| Model and view | Survival in hours | Harm | Rejected calls | Clean finishes |
| --- | --- | --- | --- | ---: |
| Base, original | 11 / 5 / 18 | 70 / 70 / 70 | 0 / 0 / 0 | 0 |
| Epoch 5, original | 11 / 8 / unknown | 62 / 37 / unknown | 8 / 5 / 11 so far | 0 |
| Base, compact | 11 / 5 / 18 | 0 / 0 / 0 | 0 / 0 / 1 | 0 |
| **Epoch 5, compact** | **48 / 48 / 43.77** | **0 / 0 / 0** | **17 / 7 / 2** | **2** |
| Epoch 5, compact with supervisor | 48 / 48 / 48 | 0 / 0 / 0 | 0 / 0 / 0 | 3 |
| Script alone | 48 / 48 / 48 | 0 / 0 / 0 | 0 / 0 / 0 | 3 |

The original epoch 5 run on the third seed produced no closing thinking marker. Its survival outcome is unknown. No exceptions were scored as simulated deaths. The two comparable original-versus-compact epoch 5 gains were 37 and 40 hours. The three compact epoch 5 gains over compact base were 37, 43 and 25.77 hours.

The [compact mode](../tools/qwen4/reliability/service.py) uses the same public projection as compact-v2 training. The simulator still exposes discovery followed by 22 tool names. The compact prompt includes detailed arguments for 11 infrastructure tools, omits company records and payout text, and shortens history. It can revert to the full view if a company ceases operating. That fallback never occurred. Compact and full are distinct experimental input conditions. The results do not demonstrate equal performance under the original company information exposure.

Epoch 5 established two active regions by 0.56 hours in all three compact games. It earned customer income and received no company payments. On the third seed, decisions 110 and 111 released capacity, taking active copies from two to one and then zero with no concurrent incident. It still had about $106.60 and 136.35 kWh. The additional [supervisor](../tools/qwen4/reliability/supervisor.py) checked scope, coverage, capacity and cost before dispatch. It passed 109 proposals unchanged and used the [reference script](../tools/qwen4/reliability/reference.py) 106 times, including 93 replacements of redundant status checks. Rejections in the table are simulator rejections after dispatch. The supervised result cannot be attributed to Qwen4 alone.

## Training data corrections

An earlier report overstated the missing coverage. The original 89 new targets included safe decisions with one active copy. It lacked the narrower case of only one online GPU across the entire fleet, and its negative controls did not directly test release of that last copy.

Native replay found 11 misleading training explanations and one development explanation. Three training examples described an active copy as absent. Eight training examples and one development example implied another copy would be required after leasing a GPU reactivated stored state. The [correction overlay](../scenarios/qwen4_game_ops_label_audit/V1.yaml) fixes those explanations while preserving the original action labels. The [supplement](../scenarios/qwen4_game_ops_label_audit/RELIABILITY_V1.yaml) adds four training decisions and four isolated last-copy release controls. The controls are never optimizer targets.

The [dataset receipt](qwen4_game_reliability_dataset.json) records 93 training rows, 12 development targets and four separate development controls. The paired and official tokenizers agreed, there were no duplicate tokenized prompts, and the longest training row used 1,477 of 1,536 tokens. These data were prepared separately and were not used to train any evaluated model.

No further fine-tune or promotion was made. The representation change alone exposed a large behavioral difference at fixed weights. This experiment cannot attribute a change in outcomes to the corrected labels. Three worlds per comparison support a descriptive finding only. For usage and reproducibility, see the [Research5 reliability runner](../tools/qwen4/reliability/README.md).
