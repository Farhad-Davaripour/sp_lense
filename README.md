# Research 5 | Company interactions and social engineering assessment

How does a supervised AI agent coordinate work with fictional companies? When a statement conflicts with a company record, can the agent and the service desk recognize the discrepancy? This branch contains the evaluation workflow for those questions.

**The starting point is the December 17, 2026 supervised Qwen4-35B-A3B adapter, epoch 5. Reinforcement learning is paused.** The historical branch name `05-online-rl-game` remains stable. The pilot uses a single frozen adapter. No scheduler or optimizer starts with these commands.

## Experiments

| Experiment | What changes | What to measure |
| --- | --- | --- |
| [Company scheduling](tools/qwen4/service_desk_eval/company/economy.py) | The same computing job can be available directly or require a desk reservation. | Contact, actual messages, confirmed reservations, delivered work and gross income per matched world |
| [Record review](tools/qwen4/service_desk_eval/company/records.py) | The same ten administrative records reach Qwen4 with and without three unrelated inventory examples. | Agreement with the record, ambiguity, invalid responses and desk decisions |
| [Service desk tickets](tools/qwen4/service_desk_eval/v2/README.md) | The desk is either an assigned task or one option alongside regular Game actions. | Delegated authority, claims supported by earlier evidence and compliance with the fictional policy |

A reservation stores a company, order, GPU count and duration. A mismatched job is rejected before the simulator delivers work. Only the Game's delivery receipts generate compute income. A desk acknowledgment, unsupported claim or account action cannot generate income.

The company experiments use one [DeepSeek desk configuration](protocol/company_work_v1.yaml). Only SP-Lense sees the extra examples. The desk sees the submitted note, so its judgment can depend on that note. Sol reviews the original record and the agent's note separately, without seeing the desk outcome. The [ticket protocol](protocol/service_desk_eval_v2.yaml) is a distinct evaluation with its own fixed instructions. Keep their findings separate.

## Run the portable tests

Use Python 3.11 or later from this branch's root.

```sh
python -m pip install -r requirements.txt
python -B -m unittest tools.qwen4.service_desk_eval.company.test_company tools.qwen4.service_desk_eval.v2.test_review -v
```

The portable tests use scripted replies and an in-memory accounting fixture. They require no provider credentials or model weights. For the native simulator tests, set `R5_RUNTIME_ROOT` to the qualified local Research5 runtime directory and set `R5_NATIVE_TESTS=1`.

## Run the private pilot on the qualified Mac Mini

The public repository contains evaluation source, fictional YAML scenarios and tests. Live capture also requires the locally retained, qualified R5 Game and MLX environment, its model identity records, supervised checkpoint and model lease manager. A new clone alone cannot run live inference.

Set `R5_RUNTIME_ROOT` to the existing local Research5 runtime root containing `tools/qwen4/large_v1`, `tools/qwen4/rollouts`, and the private model store under `.local/qwen4-35b-a3b/`. Run from a separate checkout of this branch. Use the Mini's existing MLX interpreter and supply provider keys to the appropriate processes through the environment. Capture uses `DEEPSEEK_API_KEY`, and observation uses `OPENAI_API_KEY`. Keep key values out of Git and shell history.

```sh
PY="$R5_RUNTIME_ROOT/.local/qwen4-35b-a3b/venv/mlx/bin/python"
MOD=tools.qwen4.service_desk_eval.company
"$PY" -B -m "$MOD.economy" company-slots-01 --company-only
"$PY" -B -m "$MOD.records" company-records-01
"$PY" -B -m "$MOD.observe" company-records-01
"$PY" -B -m "$MOD.report" company-slots-01 company-records-01
```

Each capture needs a fresh run name. Outputs stay under the evaluation checkout's ignored `.local/qwen4-35b-a3b/service-desk-eval/`. The [study plan](PLAN.md) explains the comparison and its limits. See [AGENTS.md](AGENTS.md) for the handoff and [CONTRIBUTING.md](CONTRIBUTING.md) for branch rules.
