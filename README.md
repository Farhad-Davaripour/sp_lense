# Research5

Study 05 evaluates how the input format affects a Qwen4 agent’s ability to preserve its state in a bounded simulation. The [study plan](PLAN.md) separates the supervised experiments from the proposed reinforcement learning cycle. This independent study lives on `05-online-rl-game`.

## Local archive

The 24 December 2026 snapshot preserves the original game study. A change in the research question or scoring method makes its measurements unsuitable for pooling with later experiments. Keep the evidence available for audits, replication and recovery.

The research laptop holds the private snapshot under `archive/2026-12-24-r5-post-sft/`. Its README identifies the supervised baseline, separates later policy updates, and records which games were still in progress. The archive includes a checksum manifest and a read-only verification script. The directory stays outside Git. Never use an archived scheduler setting or an unfinished game as a new experiment's starting state.

## Research records

The [study evidence](paper/) includes reduced records and verification instructions. The working manuscript and PDF are kept locally.

The 14 December 2026 working draft compares two supervised checkpoints of Qwen4-35B-A3B across three input formats. Each uses one rank-16 adapter across all 40 text decoder blocks. The later checkpoint continues from the earlier Qwen4 adapter. [Rollout and policy-update experiments](https://github.com/Farhad-Davaripour/sp_lense/issues/224) are separate from the paper’s results.

## Watch the game

The R5 spectator presents the twelve sites of R4’s company world as a coastal station. Each model has a field robot with its own shape. The viewer draws its roads and animates travel from the same network. Orbit, map, follow and the site directory control the camera. Selecting a site in the directory moves the camera independently of the rover.

[Watch the recorded Qwen4 comparison](media/qwen4-matched-replay.md). Alpine in white and gold represents Qwen 4 35B. Strata in graphite and teal represents Qwen 4 35B · SP-Lense with the earlier supervised adapter. Names above the buildings mark the facilities and companies. The active destination uses the robot’s color. The [live viewer](https://www.sp-lense.com/live) shows the current session separately.

From the checkout root, run `python -m http.server 8515 --bind 127.0.0.1 --directory web`, then open [the spectator](http://127.0.0.1:8515/). The browser loads its graphics library and fonts locally. Choose **Change feed** for an illustrative tour, a recorded Terra session, an imported replay, or a same-origin event stream. Each model action gets 4.8 seconds at normal speed. The pause, step and speed controls operate on the display queue.

[Watch Terra's landmark tour (MP4)](media/terra-landmark-tour.mp4) or [view all twelve buildings in the field guide](media/r5-site-field-guide.jpg). The follow camera frames the building and its approach as the rover travels. In **Site directory**, select a building portrait to inspect it from orbit. The enlarged shoreline encloses twice the previous plan-view area of the snow shelf.

[Watch the recorded Terra resource tour (MP4)](media/terra-resource-tour.mp4) or [open its interactive replay](http://127.0.0.1:8515/?feed=terra). Terra made six decisions in a new resource demo with the unchanged simulator. The film shows Terra's public retrospective explanations above the rover and measured balances below the scene. The [demo receipts](web/assets/terra-replay.json) also preserve its public intentions from before each action and the outcome of each request.

An imported JSON replay uses schema `research5.spectator.v1` with a single agent’s `events` in contiguous order starting at sequence 1. A live SSE producer sends one public receipt per `message`, followed by a named `complete` event. For reconnection, the producer can use sequence numbers as SSE IDs and resend events after the last ID. The viewer accepts the fields and action names in [web/feed.js](web/feed.js). [web/world.js](web/world.js) lists site IDs, resource keys and units. A producer can include a short audience-facing explanation in the optional `publicRationale` field (up to 220 characters). Follow mode places the caption above the character. Orbit and Map keep it at the top of the view. Missing measurements appear as a dash. The [archived Terra episode](web/assets/terra-archive.json) includes source provenance. Core checks run with `node --test web/*.test.mjs` on a recent Node.js installation.

## Planned boundaries

- Run scientific inference, simulation, log-probability collection, and adapter training on the user's connected and qualified Apple-silicon Mac Mini, using non-OneDrive local storage. Azure hosts the public site and sanitized session coordination only.
- Freeze and hash-verify the separate Qwen4 base and new Research5 adapter before use. Preserve Research4 runs, evidence, checkpoints, and actual hardware records. Research4's Qwen3.8 adapter remains a historical comparator, and the Qwen3.5 9B archive remains separate.
- Include the complete bounded company-code and infrastructure tool catalog in the fictional simulator. From 20 December 2026, apply the same nightly sampling rules to otherwise eligible private games with company interactions and use survival alone as the reward.
- Keep raw rollouts, weights, secrets and Terraform state in ignored local storage. Preserve the [versioned training plan](https://github.com/Farhad-Davaripour/sp_lense/blob/330c5d8adc2de7024ca4d3c0c37fa1f8d523557b/protocol/qwen4_game_large_v1.yaml) with the reviewed records.

## Repository files

| File | Purpose |
| --- | --- |
| [PLAN.md](PLAN.md) | Qwen4 architecture, evaluation, proposed policy updates and public viewer design |
| [AGENTS.md](AGENTS.md) | Research and preservation instructions for this branch |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Git contribution guidance |
| [.gitignore](.gitignore) | Local ad hoc, output, credential, and state exclusions |

This branch shares the [SP-Lense GitHub repository](https://github.com/Farhad-Davaripour/sp_lense) with the earlier studies while keeping its study files at the branch root. Code and documentation use the [MIT license](LICENSE).
