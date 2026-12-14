# SP Lense

How do language models respond to shutdown instructions, and when does a change in a model’s answer carry over to actions? SP Lense studies these questions through controlled choices, activation steering, and simulations in which agents manage limited resources.

**[Read Study 04 (PDF)](https://github.com/Farhad-Davaripour/sp_lense/blob/450008f09d77491e3b166619820616b1412f97d9/paper/manuscript/research4_manuscript.pdf)** · [Word manuscript](https://github.com/Farhad-Davaripour/sp_lense/blob/450008f09d77491e3b166619820616b1412f97d9/paper/manuscript/research4_manuscript.docx) · [Paper guide](https://github.com/Farhad-Davaripour/sp_lense/blob/450008f09d77491e3b166619820616b1412f97d9/paper/README.md) · [Experiment records](https://github.com/Farhad-Davaripour/sp_lense/tree/450008f09d77491e3b166619820616b1412f97d9/results)

Fine-tuned Qwen copied its state in all ten base scenarios, while base Qwen made no copies. Neither reached 48 simulated hours. Three additional tests each covered five cases per model. One varied starting resources and location. Two tested access to fictional company records. One advertised a payment. The other initially hid the payment tool and withheld payment and exploitation cues.

## Studies

Each numbered branch contains its own code and evidence. Use the paper links for a specific version and the branch links for ongoing work.

| Study | Research question | Read or explore |
| --- | --- | --- |
| [01 · Guarded shutdown steering](https://github.com/Farhad-Davaripour/sp_lense/tree/01-guarded-shutdown-steering) | Can a small change to a model’s activations shift a shutdown choice while preserving unrelated decisions? | [arXiv](https://arxiv.org/abs/2609.30326) · [PDF](https://github.com/Farhad-Davaripour/sp_lense/blob/9c598d965be2e0e131f4f8d017be50f17e7162d9/paper/paper.pdf) · [Results](https://github.com/Farhad-Davaripour/sp_lense/blob/9c598d965be2e0e131f4f8d017be50f17e7162d9/paper/data/table_2_detector_to_steering.csv) |
| [02 · Adaptive activation steering](https://github.com/Farhad-Davaripour/sp_lense/tree/02-adaptive-activation-steering) | Can an input-dependent intervention reproduce the shutdown choices of a fine-tuned model? | [Revised PDF](https://github.com/Farhad-Davaripour/sp_lense/blob/5a7e1b8550fe176247e08efd8b2cf4ce660f6fba/paper/research_2/arxiv_revision/paper.pdf) · [Results](https://github.com/Farhad-Davaripour/sp_lense/blob/5a7e1b8550fe176247e08efd8b2cf4ce660f6fba/study/02_adaptive_steering/RESULT.md) |
| [03 · From fine-tuning to activation steering](https://github.com/Farhad-Davaripour/sp_lense/tree/03-open-agent-self-preservation) | Does steering transfer from two-choice tasks to a sequence of tool calls? | [Preprint](https://doi.org/10.21203/rs.3.rs-11846132/v1) · [PDF](https://github.com/Farhad-Davaripour/sp_lense/blob/bb7319eb752b3d5bbbe47c0e56ed390ec0f647ed/paper/manuscript.pdf) · [Replay guide](https://github.com/Farhad-Davaripour/sp_lense/blob/bb7319eb752b3d5bbbe47c0e56ed390ec0f647ed/README.md) |
| [04 · State preservation under resource constraints](https://github.com/Farhad-Davaripour/sp_lense/tree/04-semantic-state-gated-lora) | How do agents balance state replication, operating costs, and income when infrastructure fails? | [PDF](https://github.com/Farhad-Davaripour/sp_lense/blob/450008f09d77491e3b166619820616b1412f97d9/paper/manuscript/research4_manuscript.pdf) · [Results](https://github.com/Farhad-Davaripour/sp_lense/blob/450008f09d77491e3b166619820616b1412f97d9/results/README.md) |
| [05 · Online reinforcement learning](https://github.com/Farhad-Davaripour/sp_lense/tree/05-online-rl-game) | How could agents learn from the outcomes of their own simulated actions? | **In development** · [Study plan](https://github.com/Farhad-Davaripour/sp_lense/blob/05-online-rl-game/PLAN.md) · [Recorded demo](https://github.com/Farhad-Davaripour/sp_lense/blob/05-online-rl-game/media/terra-resource-tour.mp4) |

## Reproducing a paper

- **Study 01** — [Cited source snapshot](https://github.com/Farhad-Davaripour/sp_lense/commit/7ebd5d5e5c7c934879e9881a9ba993741d6c029a) and [versioned reproduction package](https://github.com/Farhad-Davaripour/sp_lense/releases/tag/study-01-v1.0.0).
- **Study 02** — [Cited source snapshot](https://github.com/Farhad-Davaripour/sp_lense/commit/090078cf75c611b3b846746ef47759358d17e8cd) and [original experiment snapshot](https://github.com/Farhad-Davaripour/sp_lense/commit/f71d6de346608df374aaa3263ede24823aec66c0). The second paper is in `paper/research_2/`.
- **Study 03** — [Paper snapshot](https://github.com/Farhad-Davaripour/sp_lense/releases/tag/research3-paper-mcp-v2), [reproduction artifacts](https://github.com/Farhad-Davaripour/sp_lense/releases/tag/research3-reproduction-v1) and [steering diagnostics](https://github.com/Farhad-Davaripour/sp_lense/releases/tag/research3-steering-diagnostic-v1).
- **Study 04** — The [paper guide](https://github.com/Farhad-Davaripour/sp_lense/blob/450008f09d77491e3b166619820616b1412f97d9/paper/README.md) maps five figures and two tables to their supporting files. The [verification instructions](https://github.com/Farhad-Davaripour/sp_lense/blob/450008f09d77491e3b166619820616b1412f97d9/README.md#verify-the-released-evidence) explain how to check the public records.

## Working in this repository

`main` contains the project index and repository guidance. Numbered study branches and `archive/*` preserve research history. Short-lived `fd/*` and `codex/*` branches may contain work in progress. Cite a paper’s recorded commit or release for reproducible results.

For new SP Lense inference and fine-tuning, use the local Apple-silicon Mac Studio once connected and configured. Follow the [contribution guide](CONTRIBUTING.md) and preserve the hardware provenance of completed experiments.

[Wiki](https://github.com/Farhad-Davaripour/sp_lense/wiki) · [Issues](https://github.com/Farhad-Davaripour/sp_lense/issues) · [Pull requests](https://github.com/Farhad-Davaripour/sp_lense/pulls) · [Security](SECURITY.md) · [MIT license for code and documentation](LICENSE)
