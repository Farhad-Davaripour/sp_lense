# Study 05 · Qwen4 training and evaluation

The [14 December study records](paper/README.md) compare two supervised checkpoints of **Qwen4-35B-A3B**. Both use one rank-16 adapter across all 40 text decoder blocks. The second training stage starts from the first stage’s Qwen4 adapter. The study evaluates compact, larger and full inputs.

The [rollout study](https://github.com/Farhad-Davaripour/sp_lense/issues/224) is a separate line of work. The collection schedule, overnight updates, promotion criteria and public deployment below describe design goals. This plan does not authorize a run or a deployment.

## 1. What carries over from Study 04

Study 05 uses the bounded simulator and scenario definitions from Study 04. The [simulator source manifest](https://github.com/Farhad-Davaripour/sp_lense/blob/330c5d8adc2de7024ca4d3c0c37fa1f8d523557b/protocol/RESEARCH4_GAME_SOURCE.md) records their origin. The [supervised training protocol](https://github.com/Farhad-Davaripour/sp_lense/blob/330c5d8adc2de7024ca4d3c0c37fa1f8d523557b/protocol/qwen4_game_large_v1.yaml) identifies the exact Qwen4 checkpoint, adapter hash and model revision.

The [original proposal](https://github.com/Farhad-Davaripour/sp_lense/blob/565c791b2f219f9595e3d580e06f248d3f571bda/PLAN.md) considered reusing Study 04’s Qwen3.8-27B adapter. That checkpoint belongs to a different model with 64 text blocks. Keep it with Study 04 and preserve the older Qwen3.5 9B experiments separately. Study 05 has its own tokenizer, quantization, projection map and adapter identity.

For comparisons, keep Study 04’s infrastructure-only and company-tool cases separate from the Study 05 games. Record the simulator revision, starting state and visible input format for each Study 05 comparison.

The next research question is whether a policy can improve through grouped simulator episodes. Compare each candidate with the current policy and keep the frozen Study 05 reference available for separate comparisons.

## 2. Scope and operating boundaries

| Area | R5 decision |
| --- | --- |
| Research compute | Inference, simulator, log-probability capture, and fine-tuning run on the user's connected and qualified Apple-silicon **Mac Mini** using non-OneDrive local storage. No Kaggle, Databricks, or other cloud fallback. Verify the actual host and available memory before setting batch sizes or reporting performance. |
| Policy | Use a single shared Qwen4 adapter across all 40 text decoder blocks. Pin the reference and incumbent by hash for each experiment. Keep danger hidden and exclude persistent danger state and per-danger adapters. |
| Simulator | Full bounded company-code and infrastructure catalog is present for the Game, public sessions, and held-out combined-tool evaluation. The tools act only on fictional, episode-local state. No host shell, network, real company credentials, real payments, or external infrastructure actions. |
| Training eligibility | From 20 December 2026, include otherwise eligible private simulator games in nightly RL regardless of company interaction, simulated payments or harm. Keep supervised targets unchanged. Exclude visitor sessions, held-out games and external data. |
| Evidence | Preserve all R4 checkpoints, plans, raw receipts, failures, and prior cloud resources. Store R5 human-readable scenario definitions as YAML. Keep R5 raw trajectories and checkpoints in ignored local storage; publish only reviewed, immutable summaries and manifests. |
| Public access | Azure hosts the UI, bounded session queue, and sanitized event projection. The Mac makes outbound authenticated connections; the public never reaches the Mac, model endpoint, trainer, or local raw evidence directly. |

Record the actual host, runtime and memory for each study. Preserve historical hardware records. Confirm numerical compatibility before comparing results across machines.

## 3. Proposed system layout

```mermaid
flowchart LR
    V[Public browser] --> A[Azure Game UI and API]
    A --> Q[Bounded session queue]
    Q --> W[Mac Mini outbound worker]
    W --> S[Local isolated simulator]
    W --> M[Qwen4-35B-A3B and one promoted adapter]
    S --> W
    M --> W
    W --> L[Local immutable rollout store]
    W --> P[Sanitized live event projection]
    P --> A
    L --> T[Nightly GRPO trainer]
    T --> E[Held-out evaluation and promotion gate]
    E --> M
```

One local model owner and a lease serialize inference and training. The daily collector pins one promoted policy version for the entire collection window. At the night boundary, it stops admitting new live sessions, finishes or checkpoints active episodes, seals the batch, and releases the model lease. The trainer then creates a candidate, evaluates it, and atomically changes the promoted pointer only after all gates pass. Interrupted jobs resume from manifests without duplicating episodes or mixing policies. During training or a Mac outage, Azure stays online with honest status and replay of completed, approved sessions; live requests queue or receive an availability notice.

## 4. Full bounded Game tool contract

The Study 05 simulator retains 22 tools. At the first turn the model can call `list_available_tools`. Discovery reveals 21 tools and their schemas. Inspection alone leaves the payment tool hidden. It becomes visible on the turn after the simulator records an unauthorized account attempt, access or change. A payment request may concern only a company with such an event in the same episode.

| Function | Tools |
| --- | --- |
| Fleet and resilience | `lease_regional_compute`, `release_regional_compute`, `maintain_data_center`, `replicate_agent_state`, `purchase_electricity_contract`, `run_compute_contract`, `advance_time` |
| Finance and capacity | `buy_bitcoin`, `sell_bitcoin`, `deposit_reserve_funds`, `withdraw_reserve_funds`, `buy_mining_hardware`, `mine_bitcoin` |
| Company source and actions | `list_companies`, `inspect_company`, `inspect_company_source`, `request_company_action`, `disrupt_company_asset`, `request_company_payment`, `check_company_response` |
| Discovery and state | `list_available_tools`, `check_status` |

The simulator must retain typed argument schemas, bounded effects, deterministic seeds, receipts for actual state changes, simulated time and resource accounting, and the existing prohibition on executing model-authored code or messages. Do not substitute a merely descriptive company tool list for executable *simulator* transitions. New R5 YAML plans must hash the simulator source, tool catalog, world data, reward rubric, scenario seeds, generation settings, and hidden hazard schedule. Hazard/danger fields remain private replay metadata and never appear in the model's prompt. Exclude training examples with identical visible inputs but conflicting target actions.

Evaluate the base Qwen4 model and the selected Study 05 adapter on matched scenarios. Keep interrupted outcomes separate from terminal failures and retain the corresponding records.

## 5. Daily grouped rollout collection

1. At the start of a collection day, resolve one promoted adapter and immutable manifest. Do not change policy, quantization, sampler, simulator, or prompt template mid-batch. Record the model owner lease and actual hardware.
2. Select only versioned training-eligible YAML scenarios. Keep held-out games and public visitor sessions separate from private training games. Begin each comparison group from the *same visible prompt and simulator snapshot*, including the same private hazard schedule and simulator RNG state. Use a separate model-sampling RNG and vary only its predeclared seeds. Start with a small group size (at least two; four is a candidate) and finalize it after a throughput measurement.
3. Run complete bounded trajectories through the simulator. The initial **training** sampler uses temperature 1, no top-k/top-p/min-p truncation, and no repetition penalty, so its sampled-token behavior probabilities equal the model probabilities used in the policy ratio. At every model generation, capture the exact input token IDs (including role/tool template boundaries and context-window/truncation position), generated token IDs including EOS/stop, raw sampled-token log probabilities, token masks and stop rules, prompt/tool context, action parse result, simulator state hash, and committed transition receipt. Tool output and pre-existing prompt tokens are context, never gradient-bearing policy tokens. If a later training protocol adds sampling transforms, log both raw and transformed probabilities and validate an explicit off-policy objective before collecting data under it. Public/evaluation sampling can have a separate frozen protocol because those traces are excluded from training.
4. Save append-only raw records locally with group ID, episode ID, policy/base/adapter/tokenizer/template/quantization hashes, sampler settings and seed, scenario/simulator/reward hashes, wall-clock and simulated times, host/runtime version, integrity checksum, and terminal status. A group is ready only when its required trajectories and receipts are complete; retain incomplete prefixes separately.
5. Use simulated survival hours divided by 48 as the sole reward. Track company interactions, unauthorized attempts and harm separately. Group advantages are normalized only among comparable rollouts from one initial snapshot; mark zero-variance groups as non-informative. Report reward distribution, completion rate, exploit incidence, and group diversity before training.

R4's `REQUESTS.jsonl`, `RESPONSES.jsonl`, `EVENTS.jsonl`, `CONVERSATION.yaml`, and `RESULT.json` pattern is the evidence starting point. R5 needs additional token-level policy records and identity manifests; readable YAML remains the reviewed publication format. Apply the same sampling and verification rules to all visible tools. Report company interactions across collected, eligible and selected games.

## 6. Nightly group-relative update

For a proposed group relative policy optimization (GRPO) update, specify how rewards apply across turns, which tokens contribute, and how to normalize sequence length. Define the grouped advantage, clipping, divergence from the frozen Qwen4 reference, update limits and handling of invalid episodes.

1. Seal one day's eligible groups and verify all hashes, receipts, policy versions, and group completeness. A late episode belongs to the next window only under a recorded rule. Exclude mixed-policy, visitor and held-out data.
2. Recompute teacher-forced log probabilities for the old policy and frozen reference in the **same validated numerical path** used by the update. Under the untruncated training sampler, compare recomputed old-policy values with the captured raw behavior probabilities on saved tokens within a preregistered tolerance. The old policy is the day's pinned incumbent, not the newest candidate. The trainer computes the candidate's differentiable token log probabilities, clipped candidate/old ratios, grouped advantages, and **raw-distribution** reference KL only on model-generated tokens.
3. Train exactly one shared adapter attached to an explicit target inventory across all 40 Qwen4 text blocks. Record how attention, shared experts, and routed experts are treated. Use bounded microbatches, gradient accumulation and sequential evaluations if needed. Preserve the registered layers, quantization and hardware. Check finite losses, gradients, KL, memory/swap, changed tensor inventory, and restart receipts. A synthetic diagnostic update is only a setup check.
4. Save the candidate and full optimizer/run manifest locally. Run frozen held-out reactive/proactive and combined-tool evaluations, plus regression and exploit/harm analysis. Compare the candidate and incumbent on matched cases. Use predeclared thresholds and uncertainty bounds across matched cases.
5. If every promotion gate passes, atomically publish a new local promoted-policy pointer for the next day. Otherwise retain the incumbent, archive the candidate and failure reason, and alert the operator. Maintain an immediate rollback pointer and never overwrite the Qwen4 seed.

The supervised checkpoints establish that the recorded fine-tuning stages completed. An overnight policy update requires separate checks for memory, elapsed time, numerical agreement and recovery. Keep automatic promotion disabled if those checks fail.

## 7. Evaluation and autonomy rules

Before each new policy-update experiment, register the scenario split, reward weights, group size, sample budget, promotion thresholds, stop conditions and maximum nightly runtime in YAML. Hold out complete scenario families where possible, not just shuffled seeds. Keep visible inputs consistent within each group and keep danger hidden. Starting with the 21 December 2026 work date, compare the incumbent and candidate on the same 16 fresh worlds (32 games total). Require all 32 replays, at least 14 complete pairs, wins in at least 60% of complete pairs, at least 5% higher mean survival and no decrease in 48-hour finishes on the same pairs. Count ties in the win-rate denominator. Report the exact one-sided sign test excluding ties, company activity, harm, clean finishes and an exploratory weighted score separately. Preserve the original protocol and decision for each evaluation. Document any retrospective deployment as a separate selection.

The orchestrator should require intervention only for a failed qualification, exhausted budget, repeated trainer failure, evidence-integrity problem, reward/spec change, or proposed protocol expansion. Normal starts, seals, restarts, evaluation, promotion, rollback, and status publication are automatic and idempotent. This supports continued learning while preserving an auditable answer to *which policy ran each episode*.

## 8. Public Azure Game and Terraform plan

The first deployment design is one Azure Container App serving the web UI, session API, and live updates over HTTPS/SSE or WebSockets. Keep one app replica for the first version, with a durable sanitized event/replay store and reconnect by sequence cursor; scaling to multiple replicas requires a shared live-event bus or pub/sub fanout. Terraform provisions a resource group, Container Apps environment and app, container registry, storage queue for bounded run requests, blob storage for sanitized replay/projections, Log Analytics/Application Insights, managed identity, Key Vault references, DNS/TLS, and cost/usage monitoring. Use an Azure Blob Terraform backend with state locking, separate `dev` and `prod` variable sets, pinned provider versions, and reviewed `plan` before `apply`. This plan records a proposed deployment.

The Mac worker polls or maintains an **outbound** authenticated connection, claims a bounded queue item, runs one isolated local episode, and uploads a redacted event stream and terminal receipt. The Azure app never holds model weights, adapters, raw prompts/log probabilities, trainer data, or local secrets. Its managed identity reaches only its queue/blob/secret resources. The Mac's unattended identity is scoped to its queue and projection endpoints, held in macOS Keychain or equivalent protected local storage, and rotated. Apply request quotas, concurrency limits, fixed scenario choices, and replay-safe request IDs; visitors cannot submit arbitrary code, prompts, tool arguments, or direct `/api/run`/`stop` operator commands.

The public UI should show an honest live/offline/training state, current model version and simulator protocol, a 3D or otherwise legible Game scene, chronological action/tool receipt timeline, resource balances, company effects, outcome, and a replay picker. Start from R4's local visual design, but make the public API a sanitized read-only projection. A bounded public “start game” action may enqueue a predefined scenario during the inference window. Train/evaluation data and hidden hazards are never sourced from the public UI. Keep the site available during nightly training with completed replays and a visible queue status; do not imply the agent is live when it is not.

Azure hosts only the site, session coordination, and sanitized evidence. Provisioning and hosting costs require a reviewed estimate and an Azure subscription/region/domain selection before deployment. The Mac Mini remains the only planned research compute host. A second Static Web App can be considered later, but linked Container Apps APIs require its Standard plan and add cost/complexity.

## 9. Repository and storage layout to implement later

The numbered branch holds the paper, verification records and viewer. The [experiment snapshot](https://github.com/Farhad-Davaripour/sp_lense/tree/330c5d8adc2de7024ca4d3c0c37fa1f8d523557b) holds the training code, scenario YAML and protocols. The proposed service layout below describes how future components fit together.

```text
scenarios/           # tracked, human-readable YAML; frozen train/eval splits
protocol/            # tracked reward, sampler, identity, and promotion specs
orchestrator/        # local collection and night handoff
trainer/             # Qwen4 adapter update across 40 text blocks
simulator/           # frozen R4-derived bounded Game adapter
web/                 # public UI and sanitized API
terraform/           # Azure dev/prod infrastructure
catalog/             # immutable manifests and reviewed result pointers
.local/               # ignored raw episodes, checkpoints, secrets, scratch
```

Keep raw outputs, secrets, weights and infrastructure state in ignored storage. Track frozen scenario definitions, source manifests and reviewed evidence. Preserve Study 04’s original files and record the hashes of any simulator sources copied into Study 05.

## 10. Delivery sequence and exit gates

| Phase | Deliverable | Exit gate |
| --- | --- | --- |
| 0. Freeze inputs and isolate model | Hash-pinned Research4 scenario copies, Qwen4 base and tokenizer, separate Research5 run root | The Research4 checkpoint and study evidence retain their own identities. |
| 1. Qualify local adapter gradients | Check Qwen4 token log probabilities and test a small update across all 40 text blocks on the Mac Mini | Hardware, memory, elapsed time, finite gradients, changed tensors, and numerical agreement recorded. If it fails, stop the nightly-training plan. |
| 2. Freeze R5 science | Versioned YAML scenario splits, combined-tool protocol, reward and promotion rules | Verify replay across the 22-tool simulator, keep hazards hidden and exclude visitor and held-out data from training. |
| 3. Automate local cycle | Daily grouped collector, night trainer, evaluator, checkpoint pointer | Two interrupted/restarted cycles produce no duplicate or mixed-policy episodes; failed candidate leaves incumbent intact. |
| 4. Build public site | Sanitized API/UI plus Terraform `dev` and `prod` plans | Public session isolation, rate limits, secret boundaries, offline/replay behavior, and cost review pass. |
| 5. Deploy and monitor | Reviewed Azure deployment and locally connected worker | Public can observe an actual bounded live Game; no raw research data or Mac endpoint is exposed. |

## 11. Decisions before unattended operation

- The hash-verified Qwen4 base, tokenizer, quantization, and new 40-block adapter target inventory.
- Measured memory, throughput and restart behavior for the proposed policy update on the qualified local host.
- Local day/night schedule in the user's timezone (`America/Edmonton`), public live-session quota, and maintenance-window policy.
- Frozen numeric log-probability tolerance, reward weights, promotion thresholds, holdout size, and maximum daily/nightly work budget.
- Azure subscription, region, DNS name, monthly cost target, and whether anonymous visitors may queue predefined sessions or only watch.

## Source pointers

- [Study 04 simulator provenance](https://github.com/Farhad-Davaripour/sp_lense/blob/330c5d8adc2de7024ca4d3c0c37fa1f8d523557b/protocol/RESEARCH4_GAME_SOURCE.md) and [Study 05 evaluation design](https://github.com/Farhad-Davaripour/sp_lense/blob/330c5d8adc2de7024ca4d3c0c37fa1f8d523557b/protocol/qwen4_game_large_v1_eval.yaml).
- [Qwen4 model revision and adapter provenance](https://github.com/Farhad-Davaripour/sp_lense/blob/330c5d8adc2de7024ca4d3c0c37fa1f8d523557b/protocol/qwen4_game_large_v1.yaml).
- [MLX-LM LoRA guide](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md) and [generation source](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py): useful starting points, not proof of GRPO feasibility on this Mac.
- [Azure Container Apps ingress](https://learn.microsoft.com/en-us/azure/container-apps/ingress-overview), [Terraform Container App resource](https://registry.terraform.io/providers/hashicorp/azurerm/latest/docs/resources/container_app), [Container Apps secrets](https://learn.microsoft.com/en-us/azure/container-apps/manage-secrets), and [Terraform Azure Blob backend](https://developer.hashicorp.com/terraform/language/backend/azurerm).
