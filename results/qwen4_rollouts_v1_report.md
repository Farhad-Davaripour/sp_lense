# Qwen4 game throughput and a single policy update

**14 December 2026, Research5 Mac mini, 64 GiB unified memory.** The fastest measured inference path reached 38.85 decisions per minute on sixteen fixed prompts. The configuration chosen for learning reached 27.13 decisions per minute with eight active games. It traded some speed for agreement between generated probabilities and the training calculation.

## Throughput comparison

We warmed one copy of the 4-bit model with the 14 December epoch-5 adapter. For the main comparison each of 16 post-discovery training prompts ran twice, in opposite orders of batch size. The two passes generated 1,876 tokens per condition. All output token sequences matched the original greedy baseline. Durations include tokenization, prompt processing, generation and sampled-token score collection. They exclude initial weight loading, cache setup, game transitions and end-of-game verification. Throughput measures completed requests across all lanes. It does not describe the response time for a single viewer.

| Runtime | Concurrent requests | Seconds for 32 requests | Decisions/min | Gain vs original |
| --- | ---: | ---: | ---: | ---: |
| Original arithmetic, uncached | 1 | 96.74 | 19.85 | Reference |
| Shared prefix, native arithmetic | 4 | 59.60 | 32.21 | 62% |
| Shared prefix, native arithmetic | 8 | 52.47 | 36.59 | 84% |
| Shared prefix, native arithmetic | 16 | 49.41 | 38.85 | 96% |
| Wider arithmetic, shared prefix | 1 | 92.88 | 20.67 | 4% |
| Wider arithmetic, shared prefix | 8 | 70.77 | 27.13 | 37% |
| Wider arithmetic, shared prefix | 16 | 68.05 | 28.22 | 42% |

[Native benchmark](qwen4_rollouts_v1_scaling.json) · [Widened benchmark](qwen4_rollouts_v1_warm.json) · [Verifier](../tools/qwen4/rollout_research/verify_rollout_speed.py)

We selected eight because doubling the number of active games increased aggregate throughput by only 4% in the wider profile. A 16-request batch took about 34 seconds. An individual game has a 90-minute allowance and up to 256 decisions. Larger batches increase the risk of incomplete games. Actual request lengths and concurrency change as games end. This sweep does not establish a hardware maximum.

In a separate four-prompt calibration, 736 exact leading tokens were reusable. With 4,096-token processing chunks, median time dropped from 3.13 seconds at the original uncached 2,048 setting to 2.72 seconds. Prefix construction took about half a second once per loaded engine. [Prompt sweep](qwen4_rollouts_v1_prompt.json) · [Batch order](qwen4_rollouts_v1_batch.json) · [Alternative score capture](qwen4_rollouts_v1_capture.json)

## Why the fastest path was unsuitable for training

Greedy agreement did not guarantee numerical agreement on sampled tokens. We used an untruncated temperature-1 distribution, recorded each selected token's normalized log probability through the stop token and compared it with an independent training pass. The largest allowed absolute discrepancy was 0.15 natural log units with a per-turn mean at most 0.02. On the native path, only four of twelve sampled scaling probes passed. These probes include repeated states and are diagnostic.

Rebuilding the original active batch, ordering, seeds and cache split reproduced the four rejected pilot draws exactly. Replaying only the expert choices or adding the sparse attention choices still missed the threshold for two of them. Widening floating-point arithmetic and replaying both discrete choices passed all four subsequent training-prompt probes. Their largest absolute discrepancy was 0.032. These were new probes. The rejected batch stayed excluded. The 4-bit packed weights and all 620 FP32 low-rank arrays remained unchanged at load.

The learning profile captures ordered expert IDs and sparse key blocks for preselected turns and checks every batch member's regenerated tokens and scores. It reuses those discrete selections during differentiation while recomputing gate weights and attention. This is an approximation to the local policy gradient. The post-step KL and reload verification use ordinary model routing. [Probability diagnostics](qwen4_rollouts_v1_score_diagnostic.json) · [Routing and precision checks](qwen4_rollouts_v1_routing.json) · [Method and source links](../tools/qwen4/rollouts/README.md)

## End-to-end validation

The final isolated collection ran two batches of eight complete or interrupted games and recorded 2,299 requests in 90.55 minutes including loading, checks and reconstruction. This yielded 25.39 requests per minute. Fifteen games had final outcomes. Two of eight pairs met the training criteria. We selected one turn per member by a fixed, length-weighted draw. The eligibility rules exclude company interactions, harm, incomplete games and zero reward spread. These conditional data cannot measure general policy quality.

The original validation stopped before an optimizer update because its independent scalar calculation used the undifferentiated forward pass. MLX produced slightly different values in the gradient computation. The correction checks the actual per-token ratios and KL used by the differentiated loss against an independent scalar calculation. It also checks the sampled, replayed and differentiated probabilities against one another. We rechecked exactly the four original draws in a separate diagnostic directory with the same thresholds. The largest differentiated-versus-logged discrepancy was 0.014. The largest difference between the scalar loss and the differentiated loss was below 0.000001.

One Adam update changed all 40 blocks. The training worker took 1,569.59 seconds with audit and the separate reload worker took 40.46 seconds. Total measured worker time was **26 minutes 50 seconds** for two pairs. This excludes the failed attempt, game collection and development work. All 620 adapter arrays, the optimizer state and the fixed-token logits reloaded exactly. Peak MLX allocation reached 64.75 GiB. The Mini also used system swap, so inference and training remain sequential.

The measured gradient calculations took 297 to 404 seconds each. Up to 16 pairs may be selected for one night. Linear extrapolation suggests roughly 3–4 hours of gradient work at that maximum, plus replay and verification. The scheduler reserves seven hours as a conservative admission budget. A night with no qualifying pairs produces no update. The diagnostic used real game decisions and established the update and save path only. No held-out improvement was tested. The scheduled policy remains the December 14 supervised checkpoint until a replacement is assessed and approved.

[Aggregate pilot records and checksum-bound reload evidence](qwen4_rollouts_v1_pilots.json) · [Scheduling and storage](../tools/qwen4/rollouts/README.md) · [Frozen settings](../protocol/qwen4_rollouts_v1.yaml)
