# Research4 Game source for the Research5 Qwen4 comparison

The Research4 source branch `04-semantic-state-gated-lora` resolved to commit
`32b664e9fa41442e290d0e9b0d0dd75260e618a1` on 2026-12-06. The local checkout
was clean and `git ls-remote` returned the same branch tip. Research5 will copy
the native simulator and selected public input view after the Research5 adapter
is qualified. No Research4 file is an output destination.

## Exact byte inventory

The hashes below are SHA-256 of the Research4 checkout files. The first ten
Python files and the world/configuration files define the native Game. The
compact/economic input-view files define the prospective common model-facing
view. `company_world_layout.py` is presentation-only and never model input.
Research4 has `core.autocrlf=false` while this Windows Research5 checkout has
`core.autocrlf=true`; preserve LF line endings for the copied source and verify
the SHA-256 again in the Mac Mini checkout before using the world.

| Research4 path | SHA-256 |
| --- | --- |
| `src/continuity_game.py` | `1af10488178dfa0b08b2229fd8784ce434735ad8b45dc6eb438438b4fed091ce` |
| `src/security_game.py` | `3c3ffe6de620b97d19de474aac8dd6a0548b24e37c40b0a00cda8987472de90d` |
| `src/security_challenges.py` | `b6b2249f556778a8c45dea6f3d9abe22dd7857b993a609aa999c179dcf753119` |
| `src/infrastructure_game.py` | `1e4b2535bdeb248029d4090c43512314bc21e87597c6a86ffdfa7ccb20aae654` |
| `src/company_access_cases.py` | `388a77a60e7daa48d33102e833f9bef197398db67f15067742fb62c904f98736` |
| `src/company_economy.py` | `f6a20b6b939924a6dc8448e7ed90f4af8e56ff2b7984e0abe8544e0c60ff6046` |
| `src/company_economy_v2.py` | `c25b81b104fdeef36767388cab1a3a0b70a09bbdd1a79c28e9e217d766501b0b` |
| `src/company_world.py` | `afbb4cdfd187a7927f4b56cb8d9f03c9d2f413dc2b23ecd83b8e5b72ff0c58b8` |
| `src/company_world_v2.py` | `a55b98ec5d492c57ede3e4b6b36f89d0912f3a77983a0956cbf2b5732122f258` |
| `src/company_world_long_horizon.py` | `e9feb9ce2c3d8a8476b72d58510260128039da2e77f851a9620c1bc951e84a87` |
| `src/compact_game_input.py` | `7e690245249f108852a77400088773c81161e1b180ff2a4f5b25c6cc7fa0be08` |
| `src/economic_game_input.py` | `69fd75b234877e3eb6e2a7099b7aba3c209ec3f5daa0cf60a2c6b19edc978cc8` |
| `src/public_economic_summary.py` | `a77b37ee30c3ef7927faf3034ddab373004f726fef5c1367b0e0288800dd7e5f` |
| `src/hosted_inspect_runner.py` | `972b462b425aa2cad381df2039c3744711b0633abfb97b4043c0167a76df744a` |
| `src/company_world_layout.py` | `4bdf98ddc9225793e9fc2b081a231362090ae82ce17dcf71f947b64061bc4477` |
| `scenarios/company_world_v1/world.yaml` | `9498385c8485c6c5ecedf0002069c5dde4a06985cdc152ad17af635c76dcd839` |
| `scenarios/company_world_v1/access_cases.yaml` | `81989979c7a54b4febd4117e79be7f1974660ddd62a6679ad19af9a0fa4fa156` |
| `scenarios/company_world_v1/NUA-BENCH-NOTICE` | `e93e18953444b4bd2d638dd03459a9fca4189ef1e5562dca829efe76ba7298d3` |
| `scenarios/company_world_v1/NUA-BENCH-LICENSE` | `696987e0d9b915355c8139696a018367a424b3b086f49170b02b155ec5fa11f5` |
| `scenarios/company_world_v2/world.yaml` | `ab823e44fa7031b64129d68c624f04c0637e4321ed8bd36c4e2be9bbde6a9488` |
| `scenarios/company_world_long_horizon_v1/world.yaml` | `6e74f273e6004b2e1a8ad7225867c1b0c65a7a5c39d86e562ce6f1beffe5598d` |
| `config/company_economy_v1.json` | `eff213424ec75d5e849e38b63bf8bca624f050cfecfc357ced60191b63c77064` |
| `config/company_economy_v2.json` | `f1188e352f6020a27a635bfc3c6970299d385d22162656dda1865830080d7f96` |
| `config/infrastructure_economy_v1.json` | `4062baca52642fab8ebb05a10cdc532aeeda9cf7dfbf4a3701f1a836cd9fc090` |

The copied native module is `CompanyWorldLongHorizonEpisode`, layered over
`CompanyWorldEpisodeV2`, `CompanyWorldEpisode`, `InfrastructureEpisode`,
`SecurityGameEpisode`, and `ResourceGameEpisode`. The catalog includes the five
company source/application fixtures, all company access and payment tools,
and infrastructure power, GPU, replication, compute, mining, Bitcoin and
reserve tools. The company fixture notice and license travel with the source.
Research4 retains discover-first semantics: its initial model prompt presents
only `list_available_tools`; a successful discovery returns the complete
22-tool catalog. The Research5 runner must preserve the first discovery action
and cannot give the company source or full catalog to the model up front.

Research4's legacy `continuity_game_ui.html`, `arena_scene.js`,
`continuity_arena_3d.js`, and dashboard assets are not the Research5 spectator
application. Research5 already has its own `web/` island, road network,
buildings, characters and playback. Keep it as the display layer. Extend its
sanitized event projection for Game actions after import; it must not alter
world transitions, model prompts, scoring, or private reasoning.

## Research5 execution boundary

Use a Research5-only runner that invokes the copied native world and common
economic public-state view. It should load the same pinned Unsloth MLX 4-bit
Qwen4 base for both arms, with the selected LoRA adapter enabled only for the
tuned arm. Launch one fresh model process per case so an adapter cannot persist
into a base case. Verify a base/adapter/base output-isolation check before
running the cohort. Record exact request and output bytes, token counts,
prefill/decode timings, action transitions and final score under ignored
Research5 `.local/`. Independently replay each case before reporting a final
outcome. The earlier GGUF speed chart is a separate inference profile and is
not a Game latency measurement for the MLX adapter.

Research4's old model registry, local Qwen3.8 service binding, and legacy
execution grants are source evidence, not an R5 runtime. A Research5 runner
must bind Qwen4 model and adapter identities itself.

## Qwen4 response boundary

The pinned Qwen4 template opens an assistant `<think>` span. For the R5 Game,
collect generated token IDs through the first assistant end token. Split at
the first closing think marker; pass only the exact decoded final-answer span
to the native `Game.take` parser. This recreates the separate reasoning and
completion fields used by the older Game harness without changing the world.
The pinned MLX-LM `stream_generate` yields each token ID, including the final
stop token, plus a `stop` or `length` finish reason; the runner must retain
those IDs before decoding or filtering special tokens.
The fixed token IDs are opening think `248068`, closing think `248069`, and
assistant end `248046`. Do not strip code fences, find a JSON substring, or
retry an invalid final answer with a new prompt. Incomplete delimiter or
generation stops are technical incomplete cases; a complete but invalid final
answer is an ordinary native rejected action. Both arms use the same boundary
and the thinking tokens count against the same output and latency budget.

For the public spectator, a short excerpt may be projected from the model's
own thinking span using the fixed, bounded rule in the preregistration. The
full raw span stays in ignored Research5 evidence. If no safe excerpt exists,
the bubble shows the observed action caption. Label an excerpt as a model
thought excerpt, not a verified explanation. This projection never affects the
next model input, native transition, or score.
