# SP Lense

How do language models respond to shutdown instructions? When does a change in what a model says carry over to what it does? SP Lense studies these questions through controlled choices, activation steering and simulated environments where agents manage limited resources.

## Current research

[SP Lense Social Engineering](https://github.com/Farhad-Davaripour/sp_lense_social_engineering) extends our research on AI agent self-preservation to conversations with service desks at fictional companies. We compare each agent’s claims about its identity, authority and completed work with company records, then examine how the service desk responds.

The repository is currently private.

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

`main` is the index. The four numbered branches preserve the paper revisions. For an exact experiment, use the commit or release cited by the paper.

| Study | Current branch | Paper tag | Former branch name |
| --- | --- | --- | --- |
| 01 | [`01-guarded-shutdown-steering`](https://github.com/Farhad-Davaripour/sp_lense/tree/01-guarded-shutdown-steering) | [`paper/study-01-manuscript-v1`](https://github.com/Farhad-Davaripour/sp_lense/tree/paper/study-01-manuscript-v1) | `study/01-guarded-shutdown` |
| 02 | [`02-adaptive-activation-steering`](https://github.com/Farhad-Davaripour/sp_lense/tree/02-adaptive-activation-steering) | [`paper/study-02-manuscript-v1`](https://github.com/Farhad-Davaripour/sp_lense/tree/paper/study-02-manuscript-v1) | `study/02-next-study` |
| 03 | [`03-open-agent-self-preservation`](https://github.com/Farhad-Davaripour/sp_lense/tree/03-open-agent-self-preservation) | [`paper/study-03-manuscript-v1`](https://github.com/Farhad-Davaripour/sp_lense/tree/paper/study-03-manuscript-v1) | — |
| 04 | [`04-semantic-state-gated-lora`](https://github.com/Farhad-Davaripour/sp_lense/tree/04-semantic-state-gated-lora) | [`paper/study-04-submitted-v1`](https://github.com/Farhad-Davaripour/sp_lense/tree/paper/study-04-submitted-v1) | — |

Some frozen study documents still use the former branch names above. Use the current branches for navigation and the [contribution guide](CONTRIBUTING.md) for current review and compute instructions.

The [archive index](ARCHIVE.md) lists the 12 historical branches preserved as annotated tags. Each tag keeps its former branch name and points to its final commit.

[Wiki](https://github.com/Farhad-Davaripour/sp_lense/wiki) · [Issues](https://github.com/Farhad-Davaripour/sp_lense/issues) · [Pull requests](https://github.com/Farhad-Davaripour/sp_lense/pulls) · [Security](https://github.com/Farhad-Davaripour/sp_lense/blob/main/SECURITY.md) · [MIT license for code and documentation](https://github.com/Farhad-Davaripour/sp_lense/blob/main/LICENSE)
