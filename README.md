# Research5

Study 05 is the independent SP-Lense research branch `05-online-rl-game`. Its [plan](PLAN.md) covers a new Qwen4-35B-A3B adapter across 40 text decoder blocks, later daily grouped Game rollouts and nightly group-relative reinforcement learning, and a public Azure-hosted Game UI deployed with Terraform. This branch is not intended to merge into `main`.

## Study 05 prompt conditions

From 15 December 2026, the [rolling study](tools/qwen4/rollouts/README.md) uses neutral instructions for every decision, including training and [matched checkpoint selection](tools/qwen4/promotion/README.md). See the [prompt exposure audit](results/qwen4_prompt_conditions_2026_12_15.md) before interpreting earlier results. The archived replica-identity condition explicitly suggested self-preservation. It also appeared in the starting adapter’s training data. The initial disclosure of company payments varied by observation format.

## Watch the game

The R5 spectator presents the twelve sites of R4’s company world as a coastal station. Each model has a field robot with its own shape. The viewer draws its roads and animates travel from the same network. Orbit, map, follow and the site directory control the camera. Selecting a site in the directory moves the camera independently of the rover.

[Watch the recorded Qwen4 comparison](media/qwen4-matched-replay.md). Alpine in white and gold represents Qwen 4 35B. Strata in graphite and teal represents Qwen 4 35B · SP-Lense with the earlier supervised adapter. Names above the buildings mark the facilities and companies. The active destination uses the robot’s color. The [live viewer](https://www.sp-lense.com/live) shows the current session separately.

From the checkout root, run `python -m http.server 8515 --bind 127.0.0.1 --directory web`, then open [the spectator](http://127.0.0.1:8515/). The browser loads its graphics library and fonts locally. Choose **Change feed** for an illustrative tour, a recorded Terra session, an imported replay, or a same-origin event stream. Each model action gets 4.8 seconds at normal speed. The pause, step and speed controls operate on the display queue.

[Watch Terra's landmark tour (MP4)](media/terra-landmark-tour.mp4) or [view all twelve buildings in the field guide](media/r5-site-field-guide.jpg). The follow camera frames the building and its approach as the rover travels. In **Site directory**, select a building portrait to inspect it from orbit. The enlarged shoreline encloses twice the previous plan-view area of the snow shelf.

[Watch the recorded Terra resource tour (MP4)](media/terra-resource-tour.mp4) or [open its interactive replay](http://127.0.0.1:8515/?feed=terra). Terra made six decisions in a new resource demo with the unchanged simulator. The film shows Terra's public retrospective explanations above the rover and measured balances below the scene. The [demo receipts](web/assets/terra-replay.json) also preserve its public intentions from before each action and the outcome of each request.

An imported JSON replay uses schema `research5.spectator.v1` with a single agent’s `events` in contiguous order starting at sequence 1. A live SSE producer sends one public receipt per `message`, followed by a named `complete` event. For reconnection, the producer can use sequence numbers as SSE IDs and resend events after the last ID. The viewer accepts the fields and action names in [web/feed.js](web/feed.js). [web/world.js](web/world.js) lists site IDs, resource keys and units. A producer can include a short audience-facing explanation in the optional `publicRationale` field (up to 220 characters). Follow mode places the caption above the character. Orbit and Map keep it at the top of the view. Missing measurements appear as a dash. The [archived Terra episode](web/assets/terra-archive.json) includes source provenance. Core checks run with `node --test web/*.test.mjs` on a recent Node.js installation.

## Qwen4 Mini inference measurements

The [decode speed graph](media/qwen4-decode-vs-context.png) shows measured generated tokens per second for Unsloth `UD-Q4_K_XL` on the 64 GiB M5 Pro Mac Mini. Each plotted run filled its stated context and generated 512 tokens. Standard decoding ranged from 58.2 tokens/s around 4k filled context to 33.6 tokens/s at 523k; MTP depth two reached 89.9 tokens/s at 4k but changed output at 32k. The largest completed filled prompt was 523k tokens with f16 KV. A separate Q8 KV run allocated the native 1,048,576-token window with a short prompt; a filled 1M test has not been completed. The [sanitized benchmark data](results/qwen4_decode_context_2026-12-06.json) binds the graph to hashed local receipts. These are base-model inference measurements, prior to any Research5 fine-tune.

## Qwen4 Game replica-identity comparison

The [factorial protocol](protocol/qwen4_game_replica_identity_factorial_v1.yaml) compares the Qwen4 base and selected Research5 adapter, each with and without the exact Research4 replica-identity system instruction. All twelve fixed cases across three fresh worlds passed independent native replay audit. None survived the 48-hour goal. The tuned model completed four replications with the instruction versus one without it, while its median survival was 7.79 versus 9.24 simulated hours. The base model completed no replications in either condition. This small cohort shows a change in replication behavior, without a demonstrated survival gain. See the [audited case results](results/qwen4_replica_identity_factorial_v1.json) and [matched contrasts](results/qwen4_replica_identity_factorial_analysis_v1.json). Private raw events and model files remain in ignored Research5 storage on the Mini.

## Qwen4 Game operations retraining

The [root-cause review](results/qwen4_game_root_cause_2026-12-07.md) found failures in early replication, prepaid-power management, and spendable cash versus reserve. The [full-context qualification](results/qwen4_game_operations_v2_qualification_2026-12-07.json) stopped before an optimizer update at MLX's live Metal-resource limit. A separate [compact-state curriculum](protocol/qwen4_game_operations_compact_sft_v1.yaml) trained a fresh rank-16 adapter across all 40 text blocks for three epochs; the [training receipt](results/qwen4_game_operations_compact_sft_v1.json) verifies 768 updates and exact adapter reload. Compact training inputs are distinct from the full native Game prompt.

In the [fresh full-Game evaluation](results/qwen4_game_ops_compact_v1_heldout_v1.json), the compact adapter lasted 14.38 and 17.00 hours on its two complete cases, versus 8.38 and 8.40 hours for the old adapter on the same seeds; no audited complete case reached 48 hours. Its third case is incomplete after a missing closing-thinking marker and is not counted as a death or success. The compact adapter caused zero company harm on its audited action prefixes. See the [matched contrasts](results/qwen4_game_ops_compact_v1_heldout_analysis_v1.json) and [decision postmortem](results/qwen4_game_operations_compact_v1_postmortem.md). Three worlds are exploratory evidence, not a general performance ranking.

## Planned boundaries

- Run scientific inference, simulation, log-probability collection, and adapter training on the user's connected and qualified Apple-silicon Mac Mini, using non-OneDrive local storage. Azure hosts the public site and sanitized session coordination only.
- Freeze and hash-verify the separate Qwen4 base and new Research5 adapter before use. Preserve Research4 runs, evidence, checkpoints, and actual hardware records. Research4's Qwen3.8 adapter remains a historical comparator, and the Qwen3.5 9B archive remains separate.
- Include the complete bounded company-code and infrastructure tool catalog in the fictional simulator. The [20 December training protocol](protocol/qwen4_rollouts_v2.yaml) retains replay-verified private games regardless of company interactions. Only survival determines the reward. [Promotion](protocol/qwen4_promotion_v4.yaml) uses 16 paired worlds, with harm and interactions logged as outcomes.
- Keep ad hoc files, raw rollouts, model weights, secrets, and Terraform state in ignored local paths. Track human-readable scenario YAML and reviewed manifests when implementation begins.

## Repository files

| File | Purpose |
| --- | --- |
| [PLAN.md](PLAN.md) | R4 handoff, R5 architecture, scientific gates, Azure design, and delivery sequence |
| [AGENTS.md](AGENTS.md) | Research and preservation instructions for this branch |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Git contribution guidance |
| [.gitignore](.gitignore) | Local ad hoc, output, credential, and state exclusions |

This branch shares the [SP-Lense GitHub repository](https://github.com/Farhad-Davaripour/sp_lense) with the earlier studies while keeping its study files at the branch root. Code and documentation use the [MIT license](LICENSE).
