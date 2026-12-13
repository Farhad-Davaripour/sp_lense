# Larger public Game scenarios, version 1

This folder is an independent copy for the larger-view training experiment. [TRAIN.yaml](TRAIN.yaml) has 93 supervised decisions across 33 episodes. [DEV.yaml](DEV.yaml) has 12 development targets and four separate controls across six episodes. The training examples include the corrected lease explanations and the four cases in the [one-GPU supplement](../qwen4_game_ops_label_audit/RELIABILITY_V1.yaml). The simulator and past scenario files keep their original versions.

The [renderer](../../tools/qwen4/large_v1/data.py) adds recent public action results, operating events, regional allocations, company status, and all discovered tool schemas. Only infrastructure decisions become training targets. The full native simulator and the compact and expanded player views have distinct evaluation labels. The [training](../../protocol/qwen4_game_large_v1.yaml) and [evaluation](../../protocol/qwen4_game_large_v1_eval.yaml) plans specify what is compared.

## Switch versions

All paths below are relative to the Research5 root. In Finder, press Command-Shift-G and paste the absolute path starting with `/Users/fdavaripour/repos/Research5/` to open a hidden folder on the Mini.

| Component | Previous compact run | Larger-view run |
| --- | --- | --- |
| Scenarios | `scenarios/qwen4_game_operations_compact_v2/` | `scenarios/qwen4_game_large_v1/` |
| Tokenized inputs | `.local/qwen4-35b-a3b/datasets/game-operations-compact-v2/tokenized_attempt_0001/` | `.local/qwen4-35b-a3b/datasets/game-large-v1/<profile>/` |
| Adapter | `.local/qwen4-35b-a3b/game-operations-compact-v2-sft/runs/run_0001/epoch05/adapters/` | `.local/qwen4-35b-a3b/game-large-v1/run_0001/epochNN/adapters/` |
| Player | [Original compact mode](../../tools/qwen4/reliability/README.md) | [Larger view](../../tools/qwen4/large_v1/data.py) with the profile recorded in the run manifest |

For the old behavior, use the previous adapter with the original compact mode. No folder moves or changes to weights are required. The original code and scenarios also remain on `fd/212_qwen4_mini_qualification` at `0e50951`. The separate `fd/212_qwen4_large_scenarios_v1` branch contains this experiment. Neither runner changes a global default.

For independent data review, run `python -B tools/qwen4/large_v1/data.py --profile rich` with the Mini's Research5 MLX environment. This replays the frozen examples and checks the two tokenizers without loading the model or saving over existing data. Saved datasets, checkpoints, pilot attempts and raw games reside in ignored local storage.
