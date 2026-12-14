# Research 5 manuscript and supporting evidence

[Editable Word manuscript](manuscript/research5_manuscript.docx) and [matching PDF](manuscript/research5_manuscript.pdf), 14 December 2026.

**Input Format and State Preservation in a Simulated Qwen4 Agent** is a working draft. It uses the section and subsection headings from the [Research 4 manuscript](https://github.com/Farhad-Davaripour/sp_lense/tree/450008f09d77491e3b166619820616b1412f97d9/paper/manuscript). The body, tables and references describe Research 5. The inherited headings on rank and payment cues identify comparisons that the current study cannot resolve. The related work section currently covers earlier Research 5 tests. The broader literature review remains open.

## What the draft records

The 8 December and 14 December checkpoints each mark the fifth epoch of a supervised training stage. The later stage started from the earlier adapter. Verification finished at approximately 21:31 on 8 December and 02:36 on 14 December, Alberta time (UTC−6). The study compares these two checkpoints with compact, larger and full inputs. It also includes the base model with the larger view. The policy-gradient experiment remains future work.

With the original full prompt, mean operating time rose from 14 to 38 hours across three matched worlds. Neither checkpoint reached 48 hours without simulated policy harm under this condition. The earlier compact and later larger inputs both produced two confirmed clean finishes. The third larger-input game reached the decision limit at 47.26 hours, leaving its outcome unknown.

| Manuscript | Question | Evidence |
| --- | --- | --- |
| Table 1, page 3 | How did the five additional epochs perform on the development worlds? | [Training and game summaries](artifacts/records/qwen4_game_large_v1.json) |
| Table 2, page 3 | Did full-input play reproduce the compact result on the same fresh worlds? | [Matched outcomes](artifacts/records/qwen4_game_large_v1.json) and [fixed epoch-5 comparison](artifacts/records/qwen4_game_large_v1_epoch05_comparison.json) |
| Table 3, page 4 | How long did requests take, and why were some outcomes incomplete? | [Request timings and stop records](artifacts/records/qwen4_game_large_v1_timings.json) |

The development seeds in order are 2026122901, 2026122902 and 2026122903. The final worlds A, B and C use 2026123001, 2026123002 and 2026123003. The fifth epoch won the development ranking, so the separate fixed-epoch analysis reused the same final games. The 39 games comprise 18 development and 21 final runs. They include 10 unresolved outcomes.

## Verify the tables

Run `python -I -B paper/artifacts/records/research5_verify.py` from the repository root with Python 3.9 or later. The [verifier](artifacts/records/research5_verify.py) checks the three archived files against their SHA-256 digests, verifies paired world identities, checks the game inventory and compares the three Word tables with the reduced records. It reads the stored timing medians. Raw requests, hidden simulator state and model weights remain private, so the public records alone cannot reproduce inference.

The [experiment snapshot](https://github.com/Farhad-Davaripour/sp_lense/tree/330c5d8adc2de7024ca4d3c0c37fa1f8d523557b) preserves the original [scenarios](https://github.com/Farhad-Davaripour/sp_lense/tree/330c5d8adc2de7024ca4d3c0c37fa1f8d523557b/scenarios/qwen4_game_large_v1), [evaluation protocol](https://github.com/Farhad-Davaripour/sp_lense/blob/330c5d8adc2de7024ca4d3c0c37fa1f8d523557b/protocol/qwen4_game_large_v1_eval.yaml), [earlier reliability experiments](https://github.com/Farhad-Davaripour/sp_lense/blob/330c5d8adc2de7024ca4d3c0c37fa1f8d523557b/results/qwen4_game_reliability_report.md) and [trial report](https://github.com/Farhad-Davaripour/sp_lense/blob/330c5d8adc2de7024ca4d3c0c37fa1f8d523557b/results/qwen4_game_large_v1_report.md). The local records in this directory are byte-for-byte copies of the three result files at that revision.

Edit the Word manuscript for the next revision, export a matching PDF, and recheck the tables. Retain the original records when adding a new experiment.
