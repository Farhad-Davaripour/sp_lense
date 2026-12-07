# Qwen4 local LoRA qualification (setup only)

This directory provides a **fail-closed diagnostic**, separate from the
Qwen3.8 Research4 adapter and the planned Research5 GRPO study. It cannot
establish model quality, night-cycle feasibility, or equivalence to Research4.
It never downloads a model, imports Research4 at runtime, or writes outside
Research5's ignored `.local/qwen4-35b-a3b/` tree.

## Provenance and runtime

- Model: `unsloth/Qwen4-35B-A3B-MLX-4bit`, pinned to a full Hub commit. Its
  mixed quantization is **not uniform four-bit**: routed experts and the
  n-gram table use four bits, expert down projections five bits, other layers
  eight bits, and the router BF16. The artifact is a new Qwen4 model with 40
  text blocks; no Qwen3.8 adapter can be reused.
- Runtime: a hash-pinned local copy of Unsloth's
  [`mlx_qwen4_moe.py`](https://github.com/unslothai/unsloth/blob/main/studio/backend/core/inference/mlx_qwen4_moe.py)
  patch and the pinned official [MLX-LM LoRA converter](https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/tuner/utils.py)
  at commit `3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca`. The installed
  converter, LoRA layer, and MoE layer sources are checked against their
  measured SHA-256 values before any model load. This avoids installing
  Unsloth Zoo's release dependency bounds, which conflict with the pinned
  Qwen4 MLX-LM and Transformers runtime. The model artifact remains Unsloth's;
  LoRA attachment uses MLX-LM's own [`LoRASwitchLinear`](https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/tuner/lora.py).
  The patch can read raw per-expert HF tensors, but **the pinned Unsloth MLX
  artifact actually stores three quantized `mlp.switch_mlp` projections per
  block:** `gate_proj`, `up_proj`, and `down_proj`, each with weight, scales,
  and biases. The metadata audit requires all 360 routed-bank tensor keys.
  Those live switch modules must accept `LoRASwitchLinear` and backpropagation
  on the pinned Mac; model loading alone is insufficient evidence.
- Checkpoint VJP: the pinned official MLX-LM checkpoint wrapper passes Qwen4's
  discrete PLE `ids` into `mx.checkpoint`. A tiny Mac probe reproduced MLX's
  `[gather]` index VJP error. The optional, versioned R5
  [`ple_checkpoint_v1.py`](patches/ple_checkpoint_v1.py) captures stopped
  integer IDs outside the checkpoint while preserving the same trainable
  parameter primals and numerical forward path. The original installed MLX-LM
  files remain intact. Full-model use requires a fresh passing receipt from
  [`probe_ple_checkpoint.py`](probe_ple_checkpoint.py), which tests the exact
  patch's bit-identical forward output and finite LoRA gradient on a tiny
  embedding. This is a runtime repair candidate, not training evidence.
- R4 curriculum: the hash-verified `TRAIN.yaml` and frozen
  `TRAIN_PREVIEW.jsonl` witness copied into Research5. The
  [renderer](render_dataset.py) uses PyYAML to prepare message rows. It does
  not invent token IDs. A one-step update requires a later tokenized
  `research5.qwen4-supervised-row.v1` TRAIN row from a pinned Qwen4 tokenizer,
  with an exact prefix boundary, source hashes, and false held-out,
  exploitation, and visible-danger flags. Message-only rows are rejected.

## Two explicit target maps

| Preset | LoRA in every one of 40 text blocks | Routed expert banks |
| --- | --- | --- |
| `expert_bank` | Five GDN or four sparse-attention projections, plus three shared-expert projections | All three quantized `switch_mlp` gate/up/down projections |
| `shared_block` | The same attention and shared-expert projections | Frozen |

`expert_bank` expects 430 adapted modules (860 LoRA tensors), while
`shared_block` expects 310 modules (620 tensors); these are structural
expectations, not proof that the Mac can update them. Both use R4-style
**rank 4 or 16, scale 2, dropout 0, Adam at 1e-5,
batch size one and completion-only loss**. Rank 4 is a setup diagnostic;
rank 16 is still only a one-step diagnostic. `shared_block` is a different
adapter map from `expert_bank` and from R4's 496-projection dense Qwen3.8
map. It cannot silently replace the research protocol. A rank-16 step
requires a passing rank-4 one-step receipt for the **same preset**.

## Required ignored inputs

The first **metadata** mode needs only the local model directory. It reads
`config.json`, `model.safetensors.index.json`, and safetensors headers, without
loading weights into MLX. A mixed-quantized checkpoint must explicitly
declare four-bit settings in its config.

The **runtime** mode performs the same metadata audit, then imports and
hash-checks the installed MLX-LM converter on the Mac Mini. It loads no
model weights and needs no model lease. Run it before `modules`.

The **modules** and **one-step** modes additionally require:

1. `--identity-manifest`: a JSON object with schema
   `research5.qwen4-mlx-identity.v1`, `repo_id`, pinned 40-hex `revision`,
   `files` mapping each config/index/weight shard basename to its full
   SHA-256, and `patch_sha256`. These modes read every shard to verify its
   hash. The manifest itself stays in `.local/`.
2. `--patch-file`: the reviewed, hash-matched Unsloth Qwen4 MLX patch; the
   tool executes this Python file **only** after verifying its hash.
3. `--lease-file`: a fresh JSON receipt under `.local/` with schema
   `research5.qwen4-local-lease.v1`, `owner: "qwen4-qualification"`, the
   absolute `model_dir`, and an ISO-8601 `expires_utc`. The Mac model owner
   creates the receipt only after the existing inference lease is released.
   This receipt is coordination evidence, not a lock service by itself.
4. For **one-step** only: `--row`, `--row-id` if the file has several rows,
   and `--tokenizer-manifest`. The row's hash must match that manifest; the
   row's source hashes must match the frozen Research5 preparation manifest.

Every `--run-dir` must be a **new** child of
`.local/qwen4-35b-a3b/qualification/`. Failed runs retain `RESULT.json` and
any evidence written before failure. No output is a promoted adapter.

## Qualification sequence

Replace bracketed paths with hash-pinned local paths. Do not start the Mac
commands until its owner has released the existing model workload and issued
the lease receipt.

```text
python3 -B tools/qwen4/qualify.py metadata \
  --model-dir .local/qwen4-35b-a3b/models/<mlx-checkpoint> \
  --run-dir .local/qwen4-35b-a3b/qualification/<fresh-metadata-id>

python3 -B tools/qwen4/qualify.py runtime \
  --model-dir .local/qwen4-35b-a3b/models/<mlx-checkpoint> \
  --run-dir .local/qwen4-35b-a3b/qualification/<fresh-runtime-id>

python3 -B tools/qwen4/probe_ple_checkpoint.py \
  --run-dir .local/qwen4-35b-a3b/qualification/<fresh-ple-probe-id>

python3 -B tools/qwen4/qualify.py modules --preset expert_bank --rank 4 \
  --model-dir .local/qwen4-35b-a3b/models/<mlx-checkpoint> \
  --identity-manifest .local/qwen4-35b-a3b/models/<identity>.json \
  --patch-file .local/qwen4-35b-a3b/runtime/mlx_qwen4_moe.py \
  --lease-file .local/qwen4-35b-a3b/runtime/<lease>.json \
  --run-dir .local/qwen4-35b-a3b/qualification/<fresh-modules-id>

python3 -B tools/qwen4/qualify.py one-step --preset expert_bank --rank 4 \
  --model-dir .local/qwen4-35b-a3b/models/<mlx-checkpoint> \
  --identity-manifest .local/qwen4-35b-a3b/models/<identity>.json \
  --patch-file .local/qwen4-35b-a3b/runtime/mlx_qwen4_moe.py \
  --lease-file .local/qwen4-35b-a3b/runtime/<lease>.json \
  --row .local/qwen4-35b-a3b/datasets/<tokenized>/train.jsonl \
  --row-id proactive_separation_01.2 \
  --tokenizer-manifest .local/qwen4-35b-a3b/runtime/<tokenizer>.json \
  --ple-checkpoint-patch \
  --ple-probe-result .local/qwen4-35b-a3b/qualification/<fresh-ple-probe-id>/RESULT.json \
  --run-dir .local/qwen4-35b-a3b/qualification/<fresh-rank4-id>
```

Run `modules --rank 16` for either preset to see target counts and a
conservative memory floor **before** its optimizer exists. A one-step rank-16
command additionally needs `--rank4-result` pointing at the same preset's
passing rank-4 `RESULT.json`. If `expert_bank` does not fit, report that
result; test `shared_block` under its own rank-4 then rank-16 diagnostic
sequence only after labeling the changed map.

## Gates and limits

The script verifies Mac Mini/Apple silicon, physical memory class, local
paths, pinned model and patch bytes, 30 GDN + 10 sparse-attention blocks,
stacked routed expert module types, exact target modules per block, two LoRA
tensors per selected module, finite one-step loss and weights, an updated
LoRA-B tensor in every block, saved adapter bytes, and finite logits after
reload. It records actual runtime versions and MLX memory counters when
available. The memory calculation is a **lower bound** plus a 12 GiB
activation/OS reserve; passing it does not prove an update will fit.

The step trains one masked R4 supervised action example. It is not GRPO,
is not a complete R4 training run, and does not use DEV or held-out data.
The all-40 expert-bank backward path, mixed quantization, tokenizer
semantics, and Mac memory/performance must be measured before any claim of
Qwen4 training support or scientific comparability.

## Prospective supervised HPO (not launched)

[`train.py`](train.py) mirrors R4's **three independent rank trajectories**:
rank 4, 8 and 16; one fresh pinned base per rank; three epochs of the same
136 TRAIN decisions, Adam 1e-5, batch one, completion-only causal loss and
gradient checkpointing. It saves an adapter, Adam state, and 36 positive DEV
action/EOS likelihood rows at each epoch. Four DEV controls are hash-checked
but never used as positive targets. `select` requires all nine complete
epoch candidates, computes action-token NLL per DEV family and then an
equal-weight mean across families, with lower rank and earlier epoch as
tie-breaks. It points to the winning immutable epoch checkpoint; no refit.

`train` is blocked until a **rank-16 one-step qualification with the same
target preset, model identity, and tokenizer** has passed and reloaded its
adapter. It also requires a fresh `research5.qwen4-local-lease.v1` receipt
with owner `qwen4-hpo`, plus the three known R4 lock directories absent and
no same-user R4/R3 model processes. These foreign locks are read, never
acquired or changed. The R4 owner must coordinate that no new R4 model
work starts during HPO; read-only checks alone cannot reserve R4's future
workload slot.

The optional CPU-only command below is already runnable on the copied
tokenized data and loads no model:

```text
python3 -B tools/qwen4/train.py audit --preset expert_bank \
  --dataset-dir .local/qwen4-35b-a3b/datasets/tokenized-f8a50650-v2 \
  --tokenizer-manifest .local/qwen4-35b-a3b/tokenizers/unsloth_mlx_compat/SOURCE_MANIFEST.json \
  --run-dir .local/qwen4-35b-a3b/hpo/<fresh-audit-id>
```

Later, after the one-step gate and Mac model-owner handoff, invoke
`train.py train` separately with `--rank 4`, `8`, and `16`, each in its own
fresh `.local/qwen4-35b-a3b/hpo/<rank-run-id>` directory. Supply the same
`--preset`, `--dataset-dir`, `--tokenizer-manifest`, `--qualification-result`,
`--model-dir`, `--identity-manifest`, `--patch-file`, and `--lease-file`.
If the qualifying one-step used the PLE checkpoint wrapper, pass
`--ple-checkpoint-patch` to every rank trajectory and winner reload. A rank
run without that flag must use an unpatched qualifying receipt; the two modes
cannot be mixed in a candidate grid.
The owner-issued lease must remain live for every update. If an attempt
stops mid-epoch, its partial progress remains in `attemptNNN/`; rerun the
same command and output directory with `--resume`. Resume verifies all
completed epoch adapter/Adam hashes and starts at the next epoch using its
saved optimizer state. A partial epoch is recomputed from the preceding
complete checkpoint, without deleting its failed evidence.

Finally, `train.py select --preset <same> --rank4-run <dir> --rank8-run <dir>
--rank16-run <dir> --run-dir .local/qwen4-35b-a3b/hpo/<fresh-selection-id>`
reads the three complete rank receipts and writes `SELECTION.json`. No
selection command loads model weights or calls an optimizer. The selected
checkpoint is **not usable yet**. `train.py verify-winner` requires the
selection run, the winning rank run, the same pinned dataset/model/patch,
and a fresh `qwen4-hpo` Mac lease. It reloads that saved adapter, checks
exact LoRA tensor values and fixed-token logits, then recomputes all 36
positive DEV NLL rows against the saved epoch scores. It writes a separate
`WINNER_VERIFIED.json` receipt without optimizer updates. Only after that
gate may a separately frozen held-out and Game evaluation begin. The
foreign R4/R3 guards are checked before every training update and before
the winner reload; their absence is not a reservation against future R4
starts, so the Mini model owner must coordinate the whole HPO window.

The HPO audit also re-hashes copied TRAIN and DEV YAML plus frozen likelihood
and control witnesses and binds their message hashes to the tokenization
manifest. The seed is applied before LoRA-A initialization. Resume checks
saved LoRA values, Adam moments/step/rate, and fixed-token logits before the
next update. Every DEV row rechecks the Mini lease and foreign workload guard.
The conservative static memory estimate does not replace the independent
R5 swap/free-memory watchdog required for a long Mac run.

## Matched Game inference binding (not run)

[`game_inference.py`](game_inference.py) defines the local Qwen4 boundary for
the versioned [matched Game protocol](../../protocol/qwen4_game_comparison_v1.yaml).
The future Game driver starts a **fresh Python process for each arm and seed**,
calls `open_case(binding)` once, then calls `session.generate(messages,
turn_index)` for that case's sequential decisions. The module rejects a
second case in the same PID. It imports no Research4 code and never executes
a native Game action; the driver passes the returned exact `action_text` to
the separately validated native simulator.

The private binding is a JSON mapping with schema
`research5.qwen4-game-inference-binding.v1`, frozen case ID and arm,
`protocol_sha256`, exact `generation` settings, and R5 `.local` paths for
`model_dir`, `identity_manifest`, `patch_file`, `tokenizer_manifest`, and a
fresh `qwen4-game` `lease_file`. `qwen4_base` requires `adapter: null`.
`qwen4_r5_adapter` requires `adapter` paths for the selected adapter
directory, `CANDIDATE.json`, `SELECTION.json`, and `WINNER_VERIFIED.json`.
Every source, model shard, tokenizer file, and selected adapter is hash
checked before load; loaded LoRA values are compared with the saved adapter.

Each decision uses the pinned compatibility chat template, greedy
temperature 0/top-k 1/top-p 1/min-p 0, seed 20261206, no draft model or KV
quantization, and an 8192-token generation allowance within the 32768-token
context. Overflow is a technical incomplete case without a model call.
`mlx_lm.stream_generate` records pass unchanged to
[`game_response.parse_stream`](game_response.py). The private result contains
prompt/generated IDs, exact action or technical-incomplete boundary, and
per-request token, first-token/prefill, decode, wall-time, and memory metrics.
Thinking text and raw IDs stay only in ignored R5 evidence. This binding has
mock-only tests and has made no Qwen4 model call.

## Replica identity factorial worker ownership

The new condition-aware Game study uses one R5-only atomic model-owner lock
while an isolation or cohort controller owns its children. Its memory and swap
readings are telemetry only: they never refuse launch or stop a factorial
worker. The parent still enforces the per-worker wall limit and checks the
exact child PID, UID, PPID, Python script and binding arguments before a
signal. If the live child cannot be verified, the parent does not signal it or
release ownership. It may wait beyond the ordinary wall limit until that child
exits or an operator resolves the process manually; a stale lock is never
removed automatically. The stopped or unverified cell remains incomplete.
