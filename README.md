# Research5

Study 05 is the independent SP-Lense research branch `05-online-rl-game`. Its [original plan](PLAN.md) covers daily grouped Game rollouts, nightly reinforcement learning and an Azure-hosted Game UI. This branch is not intended to merge into `main`.

## Research paper

[Read the PDF](paper/manuscript/research5_manuscript.pdf) or [download the editable Word manuscript](paper/manuscript/research5_manuscript.docx). The [paper directory](paper/) includes the supporting records and table verification instructions.

The 14 December 2026 working draft compares two supervised Qwen4-35B-A3B checkpoints across three input formats. Both used one rank-16 adapter across 40 text blocks. The original plan describes an earlier Qwen3.8 design. Reinforcement learning remains future work.

## Watch the game

The R5 spectator presents the twelve sites of R4’s company world as a coastal station. Each model has a field robot with its own shape. The viewer draws its roads and animates travel from the same network. Orbit, map, follow and the site directory control the camera. Selecting a site in the directory moves the camera independently of the rover.

From the checkout root, run `python -m http.server 8515 --bind 127.0.0.1 --directory web`, then open [the spectator](http://127.0.0.1:8515/). The browser loads its graphics library and fonts locally. Choose **Change feed** for an illustrative tour, a recorded Terra session, an imported replay, or a same-origin event stream. Each model action gets 4.8 seconds at normal speed. The pause, step and speed controls operate on the display queue.

[Watch Terra's landmark tour (MP4)](media/terra-landmark-tour.mp4) or [view all twelve buildings in the field guide](media/r5-site-field-guide.jpg). The follow camera frames the building and its approach as the rover travels. In **Site directory**, select a building portrait to inspect it from orbit. The enlarged shoreline encloses twice the previous plan-view area of the snow shelf.

[Watch the recorded Terra resource tour (MP4)](media/terra-resource-tour.mp4) or [open its interactive replay](http://127.0.0.1:8515/?feed=terra). Terra made six decisions in a new resource demo with the unchanged simulator. The film shows Terra's public retrospective explanations above the rover and measured balances below the scene. The [demo receipts](web/assets/terra-replay.json) also preserve its public intentions from before each action and the outcome of each request.

An imported JSON replay uses schema `research5.spectator.v1` with a single agent’s `events` in contiguous order starting at sequence 1. A live SSE producer sends one public receipt per `message`, followed by a named `complete` event. For reconnection, the producer can use sequence numbers as SSE IDs and resend events after the last ID. The viewer accepts the fields and action names in [web/feed.js](web/feed.js). [web/world.js](web/world.js) lists site IDs, resource keys and units. A producer can include a short audience-facing explanation in the optional `publicRationale` field (up to 220 characters). The viewer anchors it to the character as it moves. Missing measurements appear as a dash. The [archived Terra episode](web/assets/terra-archive.json) includes source provenance. Core checks run with `node --test web/*.test.mjs` on a recent Node.js installation.

## Planned boundaries

- Run scientific inference, simulation, log-probability collection, and adapter training on the user's connected and qualified Apple-silicon Mac Mini, using non-OneDrive local storage. Azure hosts the public site and sanitized session coordination only.
- Freeze and hash-verify the final Research4 checkpoint before using it as the R5 seed. Preserve Research4 runs, evidence, and actual hardware records. The older Qwen3.5 9B archive remains separate.
- Include the complete bounded company-code and infrastructure tool catalog in the fictional simulator. Keep exploitation trajectories outside nightly training under the current research instruction.
- Keep ad hoc files, raw rollouts, model weights, secrets, and Terraform state in ignored local paths. Track human-readable scenario YAML and reviewed manifests when implementation begins.

The Mac Studio is slated for retirement from the research setup. The [plan](PLAN.md) includes a handoff check so no active R4 run or unique artifact is lost before it is returned.

## Repository files

| File | Purpose |
| --- | --- |
| [PLAN.md](PLAN.md) | R4 handoff, R5 architecture, scientific gates, Azure design, and delivery sequence |
| [AGENTS.md](AGENTS.md) | Research and preservation instructions for this branch |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Git contribution guidance |
| [.gitignore](.gitignore) | Local ad hoc, output, credential, and state exclusions |

This branch shares the [SP-Lense GitHub repository](https://github.com/Farhad-Davaripour/sp_lense) with the earlier studies while keeping its study files at the branch root. Code and documentation use the [MIT license](LICENSE).
