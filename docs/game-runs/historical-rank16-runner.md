# Historical rank-16 Game runner

`tools/run_rank16_infrastructure_game.py` is retained for its importable
prompt, parser, compaction and model-free checking helpers. Its direct
`--execute` path is disabled in the current checkout before reading a plan,
creating output, contacting an endpoint or making a model call.
`--describe-historical` reports the pinned pre-removal commit, source hash
and v1 plan identity. The [exact old runner](https://github.com/Farhad-Davaripour/sp_lense/blob/ebaed120835949ef6cbb999d7924ad4d82e770e1/tools/run_rank16_infrastructure_game.py)
remains retrievable there. `--smoke` remains a scripted simulator-only check.

Older frozen plans and outputs retain their original source identities.
Historical company-code, split-GPU and continuation tools import its helpers
to inspect or replay saved evidence; each has its own frozen admission rules.
Importing these helpers does **not** authorize an old wrapper to start a new
scientific episode. A future Game runner needs a **different
versioned filename**, qualified current Mini tokenizer and endpoint, a new
source closure and a newly frozen plan. Do not relabel an old v1 plan or
silently replace its source path.
