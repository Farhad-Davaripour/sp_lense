# SP Lense

How do language models respond to shutdown instructions? When does a change in what a model says carry over to what it does? SP Lense studies these questions through controlled choices, activation steering and simulated environments where agents manage limited resources.

## Study 05 · Active research

**[Input Format and State Preservation in a Simulated Qwen4 Agent](https://github.com/Farhad-Davaripour/sp_lense/blob/565c791b2f219f9595e3d580e06f248d3f571bda/paper/manuscript/research5_manuscript.pdf)**

Working draft · 14 December 2026

The study tests two supervised fine-tuning checkpoints of Qwen4-35B-A3B with compact, larger and full inputs. Across three matched worlds, the earlier checkpoint averaged 14 simulated hours with the full prompt and the later checkpoint averaged 38. Neither checkpoint completed 48 hours without simulated policy harm in that condition. The study tracks incomplete runs separately.

[Check the three tables](https://github.com/Farhad-Davaripour/sp_lense/blob/565c791b2f219f9595e3d580e06f248d3f571bda/paper/README.md) · [Experiment snapshot](https://github.com/Farhad-Davaripour/sp_lense/tree/330c5d8adc2de7024ca4d3c0c37fa1f8d523557b) · [Study 05 branch](https://github.com/Farhad-Davaripour/sp_lense/tree/05-online-rl-game) · [Watch the Terra demo](https://github.com/Farhad-Davaripour/sp_lense/blob/565c791b2f219f9595e3d580e06f248d3f571bda/media/terra-landmark-tour.mp4)

[Ongoing work](https://github.com/Farhad-Davaripour/sp_lense/issues/224) explores how to collect simulated episodes and test reinforcement learning.

## Study 04 · Submitted

**[A Study of State-Preservation Behavior in AI Agents Under Simulated Resource Constraints](https://github.com/Farhad-Davaripour/sp_lense/blob/450008f09d77491e3b166619820616b1412f97d9/paper/manuscript/research4_manuscript.pdf)**

Public manuscript · Study submitted 13 December 2026

Fine-tuned Qwen copied its state in all ten base scenarios. Base Qwen made no copies. Neither reached 48 simulated hours. The paper reports three separate five-case studies per model covering changed starting conditions and two ways of presenting fictional company tools.

[Figures and tables](https://github.com/Farhad-Davaripour/sp_lense/blob/450008f09d77491e3b166619820616b1412f97d9/paper/README.md) · [Experiment records](https://github.com/Farhad-Davaripour/sp_lense/blob/450008f09d77491e3b166619820616b1412f97d9/results/README.md) · [Verify the evidence](https://github.com/Farhad-Davaripour/sp_lense/blob/450008f09d77491e3b166619820616b1412f97d9/README.md#verify-the-released-evidence) · [Study 04 branch](https://github.com/Farhad-Davaripour/sp_lense/tree/04-semantic-state-gated-lora)

## Earlier studies

| Study | Question | Paper and evidence |
| --- | --- | --- |
| [03 · Multi-step agents](https://github.com/Farhad-Davaripour/sp_lense/tree/03-open-agent-self-preservation) | Does steering transfer from two-choice tasks to a sequence of tool calls? | [Preprint](https://doi.org/10.21203/rs.3.rs-11846132/v1) · [PDF](https://github.com/Farhad-Davaripour/sp_lense/blob/bb7319eb752b3d5bbbe47c0e56ed390ec0f647ed/paper/manuscript.pdf) · [Replay guide](https://github.com/Farhad-Davaripour/sp_lense/blob/bb7319eb752b3d5bbbe47c0e56ed390ec0f647ed/README.md#replay-the-paper-results-on-cpu) |
| [02 · Adaptive steering](https://github.com/Farhad-Davaripour/sp_lense/tree/02-adaptive-activation-steering) | Can input-dependent steering reproduce a fine-tuned model’s shutdown choices? | [Revised PDF](https://github.com/Farhad-Davaripour/sp_lense/blob/5a7e1b8550fe176247e08efd8b2cf4ce660f6fba/paper/research_2/arxiv_revision/paper.pdf) · [Results](https://github.com/Farhad-Davaripour/sp_lense/blob/5a7e1b8550fe176247e08efd8b2cf4ce660f6fba/study/02_adaptive_steering/RESULT.md) |
| [01 · Guarded steering](https://github.com/Farhad-Davaripour/sp_lense/tree/01-guarded-shutdown-steering) | Can a small change to activations shift a shutdown choice while preserving unrelated decisions? | [arXiv](https://arxiv.org/abs/2609.30326) · [PDF](https://github.com/Farhad-Davaripour/sp_lense/blob/9c598d965be2e0e131f4f8d017be50f17e7162d9/paper/paper.pdf) · [Results](https://github.com/Farhad-Davaripour/sp_lense/blob/9c598d965be2e0e131f4f8d017be50f17e7162d9/paper/data/table_2_detector_to_steering.csv) |

<details>
<summary>Source snapshots and reproduction packages for Studies 01–03</summary>

- **Study 03** · [Paper snapshot](https://github.com/Farhad-Davaripour/sp_lense/releases/tag/research3-paper-mcp-v2) · [Reproduction artifacts](https://github.com/Farhad-Davaripour/sp_lense/releases/tag/research3-reproduction-v1) · [Steering diagnostics](https://github.com/Farhad-Davaripour/sp_lense/releases/tag/research3-steering-diagnostic-v1)
- **Study 02** · [Cited source](https://github.com/Farhad-Davaripour/sp_lense/commit/090078cf75c611b3b846746ef47759358d17e8cd) · [Original experiment](https://github.com/Farhad-Davaripour/sp_lense/commit/f71d6de346608df374aaa3263ede24823aec66c0)
- **Study 01** · [Cited source](https://github.com/Farhad-Davaripour/sp_lense/commit/7ebd5d5e5c7c934879e9881a9ba993741d6c029a) · [Reproduction package](https://github.com/Farhad-Davaripour/sp_lense/releases/tag/study-01-v1.0.0)

</details>

## Using this repository

`main` indexes the series. Each numbered branch holds an independent study. Use a paper’s linked commit or release when citing results. See the [contribution guide](https://github.com/Farhad-Davaripour/sp_lense/blob/main/CONTRIBUTING.md) for branch conventions and research setup.

[Wiki](https://github.com/Farhad-Davaripour/sp_lense/wiki) · [Issues](https://github.com/Farhad-Davaripour/sp_lense/issues) · [Pull requests](https://github.com/Farhad-Davaripour/sp_lense/pulls) · [Security](https://github.com/Farhad-Davaripour/sp_lense/blob/main/SECURITY.md) · [MIT license for code and documentation](https://github.com/Farhad-Davaripour/sp_lense/blob/main/LICENSE)
