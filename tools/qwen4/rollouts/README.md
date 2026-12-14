# Local Research5 game collection and nightly training

This is a private, synchronous Research5 worker for the 64 GiB Mac mini. It starts from the 14 December rich-view epoch 5 adapter. The frequency of simulator decisions is independent of the spectator's playback timing. No public sessions, model checkpoints from other studies or external company systems participate.

## Day and night

The scheduler uses America/Edmonton civil time. Each tick starts at most one collection dispatch, or a training process followed by a fresh verification process. A kernel lock excludes simultaneous ticks. A separate host-wide Research5 model lock excludes overlapping inference, benchmarking, training or verification. Hardware, lease, earlier study locks, model identity, adapter weight values, runtime and tokenizer pins are checked locally. Free memory and swap are telemetry only.

| Local time | Work |
| --- | --- |
| 07:00, 11:00, 15:00 and 19:00 | Start four independent pairs together per dispatch. A missed start can be caught up until 20:00. At most 16 pairs (32 games) are collected per day. |
| 22:00 to 07:00 next day | Use the day that just ended. Freeze all complete dispatch receipts. Run one candidate update when there is eligible signal and at least seven hours remain, including 20 minutes reserved for verification. |
| After a candidate is saved | Exit the trainer and reload the candidate in a fresh process. Preserve the base, all older adapters and the previous policy. |

The nightly budget is an upper bound. A worker finishes as soon as its work is done. With no eligible pairs or only equal-reward pairs, there is no update. Interrupted work remains available for review. Do not rerun the same reservation, overwrite evidence or remove a model lock to force progress. Each work date has its own policy fingerprint and write-once records.

## Inference

The rich observation, replica-identity instruction, simulator and discovery-first set of 22 fictional tools are unchanged. Exact prompt tokens must match before a saved prefix can be copied. A copied cache includes recurrent and n-gram state as well as attention and indexer tensors. Each turn has a fresh random key derived from the pair, member and decision. One MLX engine batches active games, dropping games from the next dispatch round as they terminate.

The [rollout protocol](../../../protocol/qwen4_rollouts_v1.yaml) uses temperature 1, full support and no repetition penalty. The policy is stochastic, unlike the earlier greedy evaluation. Each request has a 768-token generation allowance for this training protocol. The engine saves generated IDs through the stop token with the normalized sampled log probabilities in FP32. Prompt tokens and tool returns have zero loss weight. Any failure to close the response or complete the trajectory makes the entire pair ineligible. No completion is truncated for gradient computation.

## What is learned

Each pair starts on the same private training world with independent sampling. Only supervised-curriculum training seeds are eligible. The group verifier recreates observations, checks the action and token boundaries, replays transitions and verifies the evidence digests. A company interaction, policy violation, non-training action, overlong sequence, technical stop or decision-limit stop excludes the pair. These exclusions condition the learning data on behavior and can bias it. Report the number excluded with the outcomes.

The first pilots inherited an eleven-action list from the earlier compact input format. The current `simulated_resources_v2` eligibility rule explicitly lists fifteen game resource actions, including the simulator's own virtual asset transactions. It accepts numeric reserve amounts under the game's own parser. The seven company actions are disjoint from this list. No earlier group can be relabeled or transferred to the new policy fingerprint.

The return is completed survival time divided by 48 hours. The advantage is centered within a pair and divided by its population standard deviation. At equal returns the pair carries no relative signal. For each member one turn is drawn with probability proportional to its generated length. Its mean token loss is an unbiased estimate of that trajectory's mean token loss conditional on the eligible group. This trades more sampling variance for a bounded night. The trainer takes one average over the equal-size groups, clips the aggregate gradient norm at 1 and applies one Adam step at a learning rate of 0.000001.

Before computing gradients, the trainer scores each preselected completion under the frozen old policy. Absolute log probability error must be at most 0.15 for every token and at most 0.02 on average for every draw. A mismatch stops the whole batch without redrawing. The importance ratio uses the recorded behavior score in its denominator. The surrogate clips ratios to 0.8 through 1.2, with a full-distribution KL penalty relative to the frozen checkpoint. The starting policy is also the reference. Thus the initial KL contribution is zero and the replay bounds normally keep ratios inside the clipping interval. The trainer measures KL again after the step. A single step does not demonstrate the benefit of multi-step clipping.

The candidate is an isolated research artifact. Verification checks all 40 blocks, 310 LoRA module pairs, the adapter values, optimizer state and probe logits. The routed expert weights stay frozen. Successful reload establishes technical integrity only. Every new collection window still starts from the same pinned adapter. There is no automatic replacement or claim of cumulative learning. Advancing the policy requires a separate matched held-out assessment and a new approved policy pin.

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

The scheduler emits a macOS user LaunchAgent with `schedule.py plist`. The LaunchAgent invokes `tick --unattended` every five minutes while the account is logged in. Use the Mini's local MLX interpreter to generate it. The machine must be awake. The LaunchAgent must also have an explicit policy fingerprint matching `schedule.py opt-in` at `.local/qwen4-35b-a3b/rollouts/v1/schedule/ENABLED.json`. These two commands only print their output. Changing code or configuration invalidates the fingerprint. To pause future automatic jobs, move that opt-in file out of the schedule directory while retaining the evidence. A failed stage writes a persistent stop receipt. Resolve the specific failure before archiving the stop record.

All stage reservations, logs, outcomes, adapter files, optimizer payloads and raw token evidence live under ignored `.local/qwen4-35b-a3b/rollouts/v1/`. The schedule, days, benchmarks and diagnostic pilots have separate subdirectories. The [benchmark verification script](../rollout_research/verify_rollout_speed.py) checks the reduced records on either host without loading model weights.
