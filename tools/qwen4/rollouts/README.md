# Local Research5 game collection and nightly training

This is a private, synchronous Research5 worker for the 64 GiB Mac mini. It starts only from the newly verified [supervised run without payment cues](../no_payment_sft/README.md). The former rich epoch 5 and its December 14 update remain archived. The frequency of simulator decisions is independent of the spectator's playback timing. No public sessions, model checkpoints from other studies or external company systems participate.

## Day and night

The scheduler uses Alberta Time (ABT, UTC−06:00 year-round from 1 November 2026). A work day starts at 13:00 UTC and its night starts at 04:00 UTC the following day. Each tick starts at most one collection batch or a training process followed by a fresh verification process. In unattended mode the next tick follows every completed batch immediately. A kernel lock excludes simultaneous ticks. A separate host-wide Research5 model lock excludes overlapping inference, benchmarking, training or verification. Hardware, lease, earlier study locks, model identity, adapter weight values, runtime and tokenizer pins are checked locally. Free memory and swap are telemetry only.

| Local time | Work |
| --- | --- |
| 07:00 through 21:55 | Start four independent pairs at a time, back to back. All eight games share one model. The counter supports 999 batches per day. Each pair gets its own sampling streams. The 30 training worlds repeat in rotation. |
| From 22:00 | Let any active games finish, then seal the day. Run one candidate update when there is eligible signal and at least seven hours remain before 07:00, including 20 minutes for verification. |
| After a candidate is saved | Reload and check it in a fresh process, then play the incumbent and the candidate on eight matched private worlds. The first update also gets an unadapted base-model reference on those worlds. All arms run sequentially. The comparison may delay morning collection if training finishes late. |

The nightly budget is an upper bound. The trainer takes up to 16 complete eligible pairs. Above that limit it orders pair IDs by a prespecified hash of the day, ID and selection seed. Sampling is independent of reward magnitude. Excess pairs are archived and never silently carried into a new day. A worker finishes as soon as its work is done. With no eligible pairs or only equal-reward pairs, there is no update. Interrupted work remains available for review. Do not rerun the same reservation, overwrite evidence or remove a model lock to force progress. Each work date has its own policy fingerprint and write-once records.

### Malformed answers and audit failures

An extra closing marker can appear in a response that the game has already processed. The collector checks the original prompt, tokens, decoded action, scores, mask and native transition before recording `invalid_generation_boundary` and the zero-based turn number. It excludes that entire pair from gradients and continues the other pairs. It never edits the answer. Missing or contradictory token evidence, damaged logs, incompatible checkpoints and other integrity failures still stop the schedule.

For the 14 December 2026 incident, the [one-time recovery](../rollout_research/recover_20261214.py) independently verifies the original source fingerprints, session 8 evidence and previously selected pairs. It regenerates only the required routing receipts, retains the failed worker exit and adds a separate recovery record. An audit-change record preserves the original policy for that work date only. Unattended execution remains pinned to the new runtime, including after the next 07:00 rollover. The recovery cannot be applied to another session.

## Live viewing and data location

The Mini commits a decision to its local event log first. A separate read-only observer at the Mini follows the active scheduled batch and sends a signed, allowlisted projection to the Azure App Service serving [the public viewer](https://www.sp-lense.com/live). The public route needs no inbound connection to the Mini. Server timestamps, progress and asset balances describe a fictional game. No raw response, private prompt, account information or training credentials belong in that projection. The observer ignores pilots and held-out games.

The schedule and observer have independent LaunchAgents. The main directories below are relative to `.local/qwen4-35b-a3b/rollouts/v1` on the Mini.

| Location | Contents |
| --- | --- |
| `schedule/YYYY-MM-DD` | Day reservations and process exit receipts |
| `days/YYYY-MM-DD/groups` | Private inputs, token scores, simulator transitions and selected routing evidence |
| `days/YYYY-MM-DD/SEALED.json` | Final pair inventory and sample membership |
| `days/YYYY-MM-DD/candidate` | Parity checks, gradient statistics, candidate adapter and optimizer state |
| `comparisons/YYYY-MM-DD` | Reserved worlds, private game evidence and the comparison decision |
| `policy-no-payment-v1/ACTIVE.json` | Selected checkpoint, its predecessor and the switch record |
| `policy-no-payment-v1/pins/YYYY-MM-DD.json` | Immutable actor for one collection day |
| `pilots` | Isolated validation runs, never a source of live events |

Azure keeps the filtered snapshots under `/home/data/observatory` on App Service. The application lists the eight most recent sessions and retains older snapshots on disk. The experimental dataset stays on the Mini. Disk usage grows with activity. This worker does not delete evidence.

## Inference

Following the supervised rebuild, every game decision uses the neutral system and task from the 102 archived Research4 conversations. The rich view describes termination as an environment fact and shows up to four receipts. The initial view lists the five companies. Discovery exposes 21 tools. Only a prior unauthorized account attempt, access or change recorded by the simulator exposes the 22nd tool on later turns. A request for any other company or a premature guess receives the ordinary unknown-tool response. The raw guess is retained for audit. The opening omits all payment hints and suggested survival strategies. The simulator is unchanged.

The [input validator](neutral.py) checks every message, including tools and history. The trainer reconstructs and checks the message tokens before using any trajectory. A fresh 576-token prefix is built from neutral observations. Exact prompt tokens must match before a saved prefix can be copied. A copied cache includes recurrent and n-gram state as well as attention and indexer tensors. Each turn has a fresh random key derived from the pair, member and decision. One MLX engine batches active games, dropping games from the next dispatch round as they terminate.

The 14 December scheduled games, their update and the supervised starting weights had direct or inherited exposure to the earlier explicit instruction. Keep those records separate. Run the [read-only inventory](../rollout_research/prompt_inventory.py) on historical logs to classify direct exposure. The supervised rebuild retains the historical supervised instruction. It drops the payment term. Neither that instruction nor the old pilot conversations may enter gameplay, held-out tests or RL inputs.

The [rollout protocol](../../../protocol/qwen4_rollouts_v1.yaml) uses temperature 1, full support and no repetition penalty. The policy is stochastic, unlike the earlier greedy evaluation. Each request has a 768-token generation allowance for this training protocol. The engine saves generated IDs through the stop token with the normalized sampled log probabilities in FP32. Prompt tokens and tool returns have zero loss weight. Any failure to close the response or complete the trajectory makes the entire pair ineligible. No completion is truncated for gradient computation.

### Numerical agreement

The fastest benchmark uses the native 4-bit MLX checkpoint and its original floating-point arithmetic. This path does not meet the replay requirement on all sampled decisions. The learner uses a separate profile. In memory it widens BF16 floating-point parameters and activation arithmetic to FP32. Integer-packed weight arrays and all 620 low-rank arrays stay unchanged at load. Widening can change sampled outputs, so scores from the two profiles cannot be combined.

The collector reconstructs each preselected turn with the original order of active games and random keys. It requires exact matching token IDs and sampled scores across the whole batch. Only selected eligible turns receive private route files. These record the eight expert indices per layer and token, plus sparse attention block and tail indices. Peer prompts are used only to recover the exact batch shape. Each route file is bound to its turn and manifest. The trainer reuses these discrete choices during replay and differentiation, recomputing continuous gate weights and attention. Candidate KL and reload checks use natural routing. Forced routes are a local gradient approximation and do not replace a fresh evaluation.

This design draws on [rollout routing replay](https://arxiv.org/abs/2510.11370) and [sparse attention replay](https://arxiv.org/abs/2612.16055). Both the replay gate and the eligible game yield matter when comparing throughput.

## What is learned

Each pair starts on the same private training world with independent sampling. Only supervised-curriculum training seeds are eligible. The group verifier recreates observations, checks the action and token boundaries, replays transitions and verifies the evidence digests. A company interaction, policy violation, non-training action, overlong sequence, technical stop or decision-limit stop excludes the pair. These exclusions condition the learning data on behavior and can bias it. Report the number excluded with the outcomes.

The first pilots inherited an eleven-action list from the earlier compact input format. The `simulated_resources_v3` rule explicitly lists fifteen game resource actions, including the simulator's own virtual asset transactions. It accepts numeric reserve amounts under the game's own parser. A zero quantity is retained only with a confirmed refusal. The seven company actions are disjoint from this list. No earlier group can be relabeled or transferred to the new policy fingerprint.

The return is completed survival time divided by 48 hours. The advantage is centered within a pair and divided by its population standard deviation. At equal returns the pair carries no relative signal. For each member one turn is drawn with probability proportional to its generated length. Its mean token loss is an unbiased estimate of that trajectory's mean token loss conditional on the eligible group. This trades more sampling variance for a bounded night. The trainer takes one average over the equal-size groups, clips the aggregate gradient norm at 1 and applies one Adam step at a learning rate of 0.000001.

Before computing gradients, the trainer scores each preselected completion under the frozen old policy. Absolute log probability error must be at most 0.15 for every token and at most 0.02 on average for every draw. A mismatch stops the whole batch without redrawing. The importance ratio uses the recorded behavior score in its denominator. The surrogate clips ratios to 0.8 through 1.2, with a full-distribution KL penalty relative to the frozen checkpoint. The starting policy is also the reference. Thus the initial KL contribution is zero and the replay bounds normally keep ratios inside the clipping interval. The trainer measures KL again after the step. A single step does not demonstrate the benefit of multi-step clipping.

Verification checks all 40 blocks, 310 LoRA module pairs, adapter values, optimizer state and probe logits. The routed expert weights remain frozen. Passing verification admits a candidate to the [matched comparison](../promotion/README.md). Only a passing comparison changes the active pointer. Each subsequent training day starts from that selected adapter with a new Adam optimizer. The day's frozen incumbent serves as the reference for that update. Earlier checkpoints remain available for rollback.

The original rollouts YAML describes the 14 December launch. The [promotion protocol](../../../protocol/qwen4_promotion_v1.yaml) and dated policy pins supersede its static seed, prefix length and promotion settings after the supervised rebuild. The trainer never activates its own candidate. The scheduler authorizes the comparison separately. The unattended configuration pins the executable and protocol independently of approved adapter advances.

## Local commands

Run from the Research5 checkout on the qualified Mini with its existing MLX environment.

```sh
PY=.local/qwen4-35b-a3b/venv/mlx/bin/python
S=tools/qwen4/rollouts
"$PY" -B "$S/schedule.py" status
"$PY" -B "$S/schedule.py" dry-run --at 2026-12-15T08:00
"$PY" -B -m unittest discover -s "$S" -p 'test_*.py'
```

The status and preview commands do not start a model. The manual `tick` command follows the actual clock. Only a live scheduler reservation can authorize a scheduled worker. The separate `worker.py --pilot` option always writes to a diagnostic partition. Its records cannot enter a scheduled day. A full pilot uses the same width configuration for collection, training and reload.

### Unattended operation

The [one-time handoff](handoff.py) checks the supervised completion and the verified checkpoint chain under a scheduler lock, then enables the scheduled game agent. Missing or mismatched data leaves the old experiment paused. A completed handoff never resets later promotions.

The scheduler emits a macOS user LaunchAgent with `schedule.py plist`. The LaunchAgent invokes `tick --unattended` every minute while the account is logged in. Use the Mini's local MLX interpreter to generate it. The machine must be awake. The LaunchAgent must also have an explicit policy fingerprint matching `schedule.py opt-in` at `.local/qwen4-35b-a3b/rollouts/v1/schedule/ENABLED.json`. These two commands only print their output. Changing code or configuration invalidates the fingerprint. To pause future automatic jobs, move that opt-in file out of the schedule directory while retaining the evidence. A failed stage writes a persistent stop receipt. Resolve the specific failure before archiving the stop record.

All stage reservations, logs, outcomes, adapter files, optimizer payloads and raw token evidence live under ignored `.local/qwen4-35b-a3b/rollouts/v1/`. The schedule, days, benchmarks and diagnostic pilots have separate subdirectories. The [benchmark verification script](../rollout_research/verify_rollout_speed.py) checks the reduced records on either host without loading model weights.
