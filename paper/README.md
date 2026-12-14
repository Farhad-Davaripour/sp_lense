# Research 5 study records

The working Word manuscript and PDF are local drafts. Git ignores new files in this folder. The existing reduced records and their verifier remain available for the 14 December 2026 experiment.

| Evidence | Contents |
| --- | --- |
| [Study records](artifacts/records/qwen4_game_large_v1.json) | Five additional training epochs, development games, checkpoint selection and three fresh matched worlds |
| [Fixed epoch-5 comparison](artifacts/records/qwen4_game_large_v1_epoch05_comparison.json) | Paired comparisons of the earlier compact checkpoint and the later checkpoint with full input |
| [Timing and stop records](artifacts/records/qwen4_game_large_v1_timings.json) | Request timing, incomplete outcomes and observed stop reasons |

Run `python -I -B paper/artifacts/records/research5_verify.py` from the repository root. The verifier checks record hashes, world pairing and the game inventory. When the local Word file is present, it also compares all three tables against these records. Add `--require-manuscript` for a local paper review that must include this check.

The [original experiment snapshot](https://github.com/Farhad-Davaripour/sp_lense/tree/330c5d8adc2de7024ca4d3c0c37fa1f8d523557b) preserves the protocols, code and source records. The reduced records cannot reproduce model inference. Private game logs and weights remain outside Git.
