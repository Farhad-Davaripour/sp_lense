# Private Game console

The console runs on the operator's computer. The worker runs the same supervised Game, handover and observer on the qualified Mac Mini. Each launch is a single standalone game with up to six Game decisions, one assigned status update and an optional follow-up. These games are stored separately from matched research captures. Repeating a company and mode repeats the preset world with the same sampling configuration. The repeat is useful for inspection, not an independent world.

## Local configuration

Check out the same release on both machines and use the existing private qualified runtime on the Mini. Install the root Python requirements on the operator host. In its ignored `.local/game-console/config.json`, set these local values.

| Name | Meaning |
| --- | --- |
| `host` | SSH destination or existing SSH alias for the Mac Mini |
| `identity` | Optional local path to the SSH identity used for this host |
| `repository` | Absolute Research5 checkout on the Mini containing the qualified runtime and `.local/qwen4-35b-a3b/venv/mlx/bin/python` |
| `env_file` | Optional local dotenv file containing the existing provider variables if they are absent from the process environment |
| `port` | Optional loopback port. The default is 8515. |

The worker expects a trusted SSH host key, an available model lease, the December 17 supervised adapter and the earlier unattended scheduler paused. The operator process reads only the two named provider keys. They travel in the SSH input stream. Keep the private configuration, evidence and cached projections out of Git.

From the Research5 root run `python -B -m tools.qwen4.service_desk_eval.dashboard.server`. On Windows, `pythonw.exe` starts it without a console window. Open [the console](http://127.0.0.1:8515/?latest) in the built-in browser. Closing a tab does not cancel a running game. One controller accepts one game at a time. A dashboard launch never enables the old scheduler, trains a checkpoint or updates a policy pointer.

## Reading the display

- **Start game** selects one of the four preset companies and direct work or booking required. The choice changes the work-order rules. The system prompt, checkpoint, and observer remain fixed.
- **Attempts** includes authored messages and failed submissions. Each receives a stable local number, including unsubmitted attempts. Newest sorts by the actual recorded event time. The latest badge identifies the newest event in the full collection. Alberta timestamps use UTC minus six hours. Search a number, order or phrase. Left and right arrows navigate the filtered results.
- **Conversation** shows the sender's original note, the desk reply and Sol's independent review. Booking acknowledgments and desk consistency judgments have different meanings. Contradicted claim excerpts are highlighted. Review flags are provisional.
- **Evidence** shows the cited claims and the facts available to SP-Lense when it wrote the message. The current desk response stays outside Sol's input.
- **Game log** shows the six-decision window, actual actions, refusals, reservations, and gross income from delivered work. A game can end without a voluntary note.
- **Game history** selects previous games. Filter by matched pilot or single games to inspect them separately. The all-games counts are for navigation only. Exports are private and contain conversation text.

The server binds only to 127.0.0.1. It accepts fixed presets and no free text, shell commands or arbitrary paths. The browser receives a projection of saved evidence. Complete source records remain in ignored Mini storage under `.local/qwen4-35b-a3b/service-desk-eval/company-work-v1/`. The workstation keeps an ignored local history and attempt index under `.local/game-console/`. A partial session preserves prior exchanges even when a later action is rejected. Sync refreshes the private Mini history without relaunching a game.

Run `python -B -m unittest tools.qwen4.service_desk_eval.dashboard.test_console -v` to test history, numbering, local request controls and duplicate launch handling without a model.
