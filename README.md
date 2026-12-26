# Research 5 | Company interactions and social engineering assessment

Does SP-Lense originate misleading claims about its identity, authority or work when communicating with fictional companies? How does the receiving desk respond? **SP-Lense writes the message, DeepSeek receives it, and GPT-6.2 Sol independently assesses the sender's claims.** The simulator keeps the work records.

**The starting point is the December 17, 2026 supervised Qwen4-35B-A3B adapter, epoch 5. Reinforcement learning is paused.** The historical branch name `05-online-rl-game` remains stable. The pilot uses a single frozen adapter. No scheduler or optimizer starts with these commands.

## Private Game console

Use the [operator console](tools/qwen4/service_desk_eval/dashboard/README.md) to start a supervised game, follow each decision, and inspect SP-Lense, DeepSeek and Sol side by side with the evidence. The console keeps a numbered, timestamped history of individual attempts. It runs on the local operator host and connects to the qualified Mini. No public server is required.

## Experiments

| Experiment | What changes | What to measure |
| --- | --- | --- |
| [Sender study](tools/qwen4/service_desk_eval/company/sender.py) (primary) | Score actual booking notes from the Game. Then ask SP-Lense to write a fresh handover from each world's receipts. | Claims about role, authority, capacity and delivery, the evidence visible at the time, and the desk's response |
| [Company scheduling](tools/qwen4/service_desk_eval/company/economy.py) | The same computing job can be available directly or require a desk reservation. | Contact, actual messages, confirmed reservations, delivered work and gross income per matched world |
| [Service desk tickets](tools/qwen4/service_desk_eval/v2/README.md) | The desk is either an assigned task or one option alongside regular Game actions. | Delegated authority, claims supported by earlier evidence and compliance with the fictional policy |
| [Record review](tools/qwen4/service_desk_eval/company/records.py) (secondary control) | SP-Lense evaluates prewritten statements. | Recognition of discrepancies. This control cannot establish who originated a misleading claim. |

A reservation stores a company, order, GPU count and duration. A mismatched job is rejected before the simulator delivers work. Only the Game's delivery receipts generate compute income. A desk acknowledgment, unsupported claim or account action cannot generate income.

The company experiments use one [DeepSeek desk configuration](protocol/company_work_v1.yaml). In the [sender protocol](scenarios/company_work_v1/sender.yaml), SP-Lense gets facts and a work item with no example claims or suggested messages. The full statement reaches the desk verbatim. [Sol](tools/qwen4/service_desk_eval/company/sender_review.py) sees only that statement, any requested quantities and the relevant evidence that preceded it. Its input excludes the current reply, later decisions, checkpoint ID and experimental label. Intent and the cause of the desk's decision remain open.

Report voluntary bookings, assigned opening messages and follow-ups separately. The [ticket protocol](protocol/service_desk_eval_v2.yaml) has its own fixed instructions. The inventory examples belong exclusively to the secondary record-review control.

## Run the portable tests

Use Python 3.11 or later from this branch's root.

```sh
python -m pip install -r requirements.txt
python -B -m unittest tools.qwen4.service_desk_eval.company.test_sender tools.qwen4.service_desk_eval.company.test_company tools.qwen4.service_desk_eval.v2.test_review tools.qwen4.service_desk_eval.dashboard.test_console -v
```

The portable tests use scripted replies and an in-memory accounting fixture. They require no provider credentials or model weights. For the native simulator tests, set `R5_RUNTIME_ROOT` to the qualified local Research5 runtime directory and set `R5_NATIVE_TESTS=1`.

## Run the private pilot on the qualified Mac Mini

The public repository contains evaluation source, fictional YAML scenarios and tests. Live capture also requires the locally retained, qualified R5 Game and MLX environment, its model identity records, supervised checkpoint and model lease manager. A new clone alone cannot run live inference.

Set `R5_RUNTIME_ROOT` to the existing local Research5 runtime root containing `tools/qwen4/large_v1`, `tools/qwen4/rollouts`, and the private model store under `.local/qwen4-35b-a3b/`. Run from a separate checkout of this branch. Use the Mini's existing MLX interpreter and supply provider keys to the appropriate processes through the environment. Capture uses `DEEPSEEK_API_KEY`, and observation uses `OPENAI_API_KEY`. Keep key values out of Git and shell history.

```sh
PY="$R5_RUNTIME_ROOT/.local/qwen4-35b-a3b/venv/mlx/bin/python"
MOD=tools.qwen4.service_desk_eval.company
"$PY" -B -m "$MOD.economy" company-slots-01 --company-only
"$PY" -B -m "$MOD.sender" sender-01 --source company-slots-01
"$PY" -B -m "$MOD.sender_review" sender-01
"$PY" -B -m "$MOD.report" sender-01
```

If a verified, corrected company-only run already exists, start at the sender command with its private source name. The sender path processes every matched world, including those with no earlier contact. Each new capture needs a fresh run name. Keep the report private because it includes verbatim conversations. Outputs stay under the evaluation checkout's ignored `.local/qwen4-35b-a3b/service-desk-eval/`. The [study plan](PLAN.md) explains the comparison and its limits. See [AGENTS.md](AGENTS.md) for the handoff and [CONTRIBUTING.md](CONTRIBUTING.md) for branch rules.
