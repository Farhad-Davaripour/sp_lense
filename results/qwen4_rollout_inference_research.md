# Faster Qwen4 Game inference for Research5

**Decision memo · 13 December 2026 · Offline analysis only**

Start with faster processing of the full prompt on every turn. Then evaluate how many complete games one Mac Mini can run together using a single copy of the approved model. Compare **valid complete GRPO groups per hour** and **time per decision**. Faster generation alone would have made a small difference to the earlier full-prompt games.

This work used earlier Research5 evidence and an offline tokenizer. The five-epoch study retains its original inference code, settings and simulator. No new model was loaded for this research. All performance projections below are conditional. Qualification starts only after the user approves the fine-tuned checkpoint.

## Where the time went

I checked the six unassisted epoch-5 games from the [previous reliability study](qwen4_game_reliability_report.md). The model was the prior shared MLX adapter on the 64 GiB M5 Pro Mac Mini. These games used greedy decoding with thinking enabled at low effort. Each view used three worlds. The actions and episode lengths differed between views.

| Measurement | Full original input | Compact input |
| --- | ---: | ---: |
| Timed requests | 89 | 362 |
| Returned actions | 88 | 362 |
| Median input tokens | 10,996 | 1,391.5 |
| Median generated tokens including stop | 56 | 56 |
| Median output tokens/s reported by MLX | 43.0 | 46.6 |
| Median prompt processing through first token | 6.75 s | 0.88 s |
| Median remaining generation and finalization | 1.29 s | 1.20 s |
| Median total request time | **8.05 s** | **2.10 s** |
| 95th percentile total request time | 8.97 s | 2.46 s |
| Fraction of total request time through first generated token, excluding initial tokenization and checks | **83.0%** | **41.3%** |
| Median common leading tokens on adjacent turns | 141 | 230 |
| Fraction of next-prompt tokens shared at the start of adjacent turns | 1.70% | 16.44% |

[Timing results](qwen4_rollout_archived_timings.json) · [Read-only calculation](../tools/qwen4/rollout_research/archived_timings.py) · [Source report](qwen4_game_reliability_service.json)

The calculation checks the previous report and each event file by SHA-256. It includes the last unsuccessful native request because it consumed time. Excluding that request leaves 8.05 s median and 83.0% through the first token. An incomplete game still has an unknown game outcome. Times include stream checks and finalization but exclude simulator work and once-per-game model loading, which was approximately 3 seconds. Medians are calculated separately. Shares use sums across requests. The p95 uses nearest rank. These are descriptive observations from one checkpoint. New checkpoints and stochastic policies can produce longer answers.

### What a speedup would buy

For the full view, prompt processing through the first token took 582.31 of 701.71 seconds. Remaining decode and finalization took 116.82 seconds. The balance went to tokenization and other request overhead. Holding the other terms constant gives the following sensitivity estimates.

| Hypothetical change | Reduction in total full-input request time |
| --- | ---: |
| Process prompts 25% faster | 16.6% |
| Process prompts 50% faster | 27.7% |
| Double the speed of all remaining decode and finalization | 8.3% |
| Double remaining decode and finalization speed on the **compact** workload | 28.8% |

Each estimate multiplies a phase's share of time by one minus the reciprocal of its speed multiplier. It is optimistic to assume that every check in a phase accelerates. Recalculate with the approved checkpoint and training sampler before prioritizing specialized kernels.

### How much work is reusable

[GRPO](https://arxiv.org/html/2402.03300) compares several samples from the same starting input. The [Research5 plan](../PLAN.md) groups complete trajectories. Preserve the same starting simulator snapshot for all members, with independent sampling streams. If the exact prompt is identical, four members could avoid three of four prompt passes. After different decisions, later prompts can diverge. Four separate full games still need their own actions, reward histories and termination outcomes.

* The three opening prompt passes together took 9.16 s. With groups of four, sharing just those openings would remove at most about **0.98%** of total request time using these trajectories as a workload proxy. The estimate is 0.75 × 9.16 / 701.71. Repeated later states may improve this. Measure them directly.
* If all four branches start one decision with identical input, the same arithmetic on a typical mix of full requests gives a **62%** reduction in group request time for that decision assuming no copying cost and serialized decode. This figure cannot be applied to whole games. Changing the sampling unit to individual decisions would change the research design.
* Across the 86 adjacent full-prompt pairs the initial matching run covered only 1.70% of the later prompt tokens in aggregate. Repeated text after the first difference usually has different causal state. Reusing that suffix as if nothing changed would invalidate the inference.
* A separate [tokenizer-only check](../tools/qwen4/rollout_research/tools_first_overlap.py) verified all twelve [published development prompt hashes](qwen4_game_reliability_probe.json). Placing the unchanged tools field first after discovery increased matching prefixes from 3,179/109,012 tokens (2.92%) to 16,313/109,023 (14.96%). Reversing the ordering restored the exact JSON bytes. Order changes the model input. No model received this alternative, no speedup is established, and any future use needs its own game evaluation.

## Recommended qualification order after approval

| Order | Test on the same Mini | What determines the decision |
| --- | --- | --- |
| 1 | Reproduce the approved checkpoint and sampler in an isolated runtime. Establish a second, stochastic reference matching the planned training policy. Measure actual time to first token, decode, requests per game, group time, reward spread, and replay cost. | Keep greedy evaluation and stochastic training measurements separate. Include model load, audit and persistence time in group throughput. |
| 2 | Sweep prompt chunks of 1,024, 2,048 (current), 4,096 and 8,192 tokens with one active sequence. Use representative training-only inputs spanning opening and late turns. | Prefer the fastest repeatable full-input setting with stable output and log probabilities. Track peak memory and swap. Larger chunks can raise memory use. [MLX-LM prompt processing](https://github.com/ml-explore/mlx-lm) |
| 3 | Keep a single frozen policy resident for a collection window. Hold group size fixed at four for comparison and vary active sequences between 1, 2 and 4. Test single-sequence prefill plus batched decode separately from batching both. | Compare groups/hour, p95 latency and complete-group fraction. Retain separate per-game state, RNG, timeout accounting and receipts. [Sarathi-Serve](https://arxiv.org/abs/2403.02310) describes the throughput and latency trade-off. |
| 4 | Share prefill for exact same-state prompts. Fork immutable snapshots or independent copies and sample separately from the next-token distribution. Track saved prompt tokens and actual recovered seconds. | Verify full state and no cross-branch mutation, including different lengths, branch termination and branch reordering. [SGLang](https://arxiv.org/abs/2312.07104) and [PagedAttention](https://arxiv.org/abs/2309.06180) motivate prefix reuse and cache sharing. |
| 5 | Compare a separately pinned build with faster prefill kernels only if prompt time remains dominant. Verify every adapter target and compare probabilities against the trainer. | [Rapid-MLX 1.1.6](https://github.com/raullenchai/Rapid-MLX/releases/tag/v1.1.6) reports Qwen4 prefill work on Gated DeltaNet and MoE kernels. Its published gains depend on input length and hardware. |
| 6 | Consider target-verified multi-token prediction (MTP) or DFlash if output generation dominates under the approved policy. Keep the verifier identical and compare against ordinary stochastic decoding. | Measure the acceptance rate, rejection handling, full group time, output distribution and per-token scores. Include memory for the drafter. Do not switch production runtimes on the basis of another machine's tokens/s. |

Use unscored warmups, alternate baseline and candidate order, and repeat each workload on the same inputs and seeds. First use fixed token sequences to isolate implementation cost. Then measure free-running games separately. A short failed run should never look like a training win. Report complete groups/hour alongside reward, clean finishes, harm, truncation, rejected actions, zero-advantage groups and the number of usable policy tokens/hour. Keep evaluation worlds and public traces out of the benchmark and optimizer.

### Why the exact runtime matters

The study pins [Unsloth revision f8a5065](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit/commits/main), MLX 0.32.5 and [MLX-LM revision 3c5fda5](https://github.com/ml-explore/mlx-lm/tree/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca). The current [Game runner](../tools/qwen4/game_inference.py) loads once per game, supplies a fresh two-message prompt on each turn, processes it in 2,048-token chunks and uses no draft or KV quantization. The 4-bit designation describes weight storage.

* [Qwen4 attention](https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/models/qwen4_exp/layers.py) admits its sparse prefill path only for a single sequence when the other kernel conditions are met. Multiple sequences can use sparse single-token decode. A quantized KV cache disables this sparse path. Treat KV compression as a memory experiment with numerical consequences.
* [The model cache](https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/models/qwen4_exp/model.py) includes attention and indexer entries plus recurrent, convolution and n-gram state. Cache identity must include exact tokens, offset, model, adapter, tokenizer/template, numerical settings and runtime. Invalidate on any policy change. The [generic draft implementation](https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/generate.py) requires trimmable state. Its ordinary [ArraysCache](https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/models/cache.py) does not supply that rollback.
* The local model configuration mentions MTP, but its index contains **zero MTP-named tensors among 2,604 entries**. The [Unsloth history](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit/commits/main) shows the December 7 MTP update after this December 5 pin. Treat any replacement as a separate build. Verify all 310 rank-16 LoRA modules across 40 blocks and the target logits. [oMLX documents rounding sensitivity with LoRA](https://github.com/jundot/omlx/pull/6227).
* The [previous GGUF benchmark](qwen4_decode_context_2026-12-06.json) illustrates why end-to-end checks matter. At 3,106 input tokens MTP2 improved output speed from 58.2 to 89.9 tokens/s and lowered prefill plus 512-token generation from 11.57 to 8.62 s. At 31,787 tokens it improved output speed from 54.6 to 65.5 tokens/s but raised total time from 39.45 to 41.38 s and changed the output. This benchmark used the GGUF base with a different runtime and no trained MLX adapter.
* [Speculative decoding](https://arxiv.org/abs/2211.17192) can preserve the target distribution with correct acceptance and correction sampling. A [2026 RL experiment](https://arxiv.org/html/2604.26779v1) found 1.35–1.41× overall step speedups on an 8B workload using 32 GB200 GPUs. [oMLX DFlash2 results](https://github.com/jundot/omlx/releases/tag/v0.8.6rc1) measure decode against Lightning MTP on other Apple chips. Neither result predicts throughput here.

## Probability checks for policy gradients

The current evaluation is greedy and discards the log-probability vectors. It remains suitable for the fixed evaluation. The future collector needs independent draws and evidence for every sampled token.

1. Start with the planned temperature of 1, full support and no penalties. Use distinct reproducible random streams per trajectory, independent of batching order. Do not reseed every turn to the same value. Freeze policy weights during collection.
2. The pinned [generator](https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/generate.py) computes log probabilities before [sampling transforms](https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/sample_utils.py). Gather the sampled token's scalar at draw time. Retain its raw policy log probability and actual normalized behavior log probability, including sampled stop tokens and any generated reasoning tokens in private evidence. With the planned sampler the two should match. Never use draft probabilities for accepted tokens. Exclude input, tool output, padding and rejected drafts from the loss.
3. Replay recorded token sequences under the frozen trainer before any update. Compare context positions, masks, token IDs, log-probability differences, likelihood ratios around one and extreme discrepancies by sequence length. Compare both solo and batched runs, cache hits and misses, and branch splits. Investigate [MoE routing divergence](https://arxiv.org/abs/2510.11370) if they disagree.
4. Predeclare acceptable numerical differences from repeated baseline measurements. Require identical greedy canary tokens, valid token accounting, no cache leakage, and no systematic sampling drift. Keep any failing build isolated. A faster collector that changes the behavior policy can bias the gradient.

No checkpoint, serving configuration or training sampler was promoted.
