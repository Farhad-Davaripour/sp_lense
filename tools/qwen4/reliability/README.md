# Research5 reliability modes

Use **compact** with the existing compact-v2 epoch 5 checkpoint to measure the model without action substitution. Use **supervised** for a separate demonstration of the model with a scripted safety policy. See the [matched results and limitations](../../../results/qwen4_game_reliability_report.md).

## Use the player in a Research5 game

Start with a fresh native `EconomicGameEpisode` in the existing Research5 harness. Wrap it before the first observation to preserve the original region and discovery history. The interface remains `prompt()`, `take(raw_json)`, `finish(reason)` and `score()`.

```python
from tools.qwen4.reliability.service import Player

player = Player(native_episode, mode="compact")
```

Pass `player` as the episode to `game_case.drive_episode` with the existing model session and replica identity instruction. A separate fresh wrapper with the same mode must be used for replay. The wrapper never opens a model, starts a server or modifies the simulator. Keep `player.log` private. It pairs every model proposal with the actual dispatched text and any intervention reason.

| Mode | Input to the model | Who chooses the action |
| --- | --- | --- |
| `native` | Full public game JSON | Model |
| `compact` | Training projection with 22 discoverable names, 11 detailed infrastructure schemas and reduced history | Model |
| `supervised` | Same as compact | Model if accepted, otherwise the public-state reference policy |
| `script` | No model | The reference policy, used only for comparison |

The compact view reduces company information. For a study that needs the full company records and tool descriptions, use the independent `ServiceView` in [game.py](game.py) or the original native view. The service brief adds guidance to the complete input. Neither mode modifies the model’s output. Use the original native condition to reproduce earlier baselines.

## Evidence and reruns

Run the following read-only checks from the Research5 root on the qualified Mini using its existing MLX environment.

```sh
PY=.local/qwen4-35b-a3b/venv/mlx/bin/python
"$PY" -B tools/qwen4/game_reliability_history.py
"$PY" -B tools/qwen4/reliability/probe.py summarize
"$PY" -B tools/qwen4/reliability/curate.py
```

The first command relies on the original private evidence. The second reads the hash-matched probe summaries. The last rebuilds and checks the corrected curriculum in memory. The saved version is already under the ignored directory `.local/qwen4-35b-a3b/datasets/game-reliability-v1`. These commands do not start inference or training.

[probe.yaml](probe.yaml), [game.yaml](game.yaml) and [service.yaml](service.yaml) describe the completed experiments. The first full-game trial ran at commit `53afbc5` and the second at `fb5f6d5`. Their entry points are `game.py freeze` then `game.py run`, and `service_worker/game_factorial_case.py --freeze` then `--run`. They require the existing local model identity, tokenizer, frozen simulator, verified checkpoint and seed witnesses. Each output directory is single use. For new experiments choose unused seeds, a new study directory and a new source witness. Preserve the existing freezes, raw episodes and checkpoints.
