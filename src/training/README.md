# Mini training source

This is a **new** 64 GiB Mac Mini runtime revision. It is a future rank-4,
one-layer diagnostic candidate launcher inherited from the old Game training
prototype. It is **not** the selected rank-16 all-64-block Research4 adapter,
and a successful file audit is not a Game result or a numerical-equivalence
claim. The executed rank-16 source and receipts remain in the ignored local
archive; the source bytes are also retrievable at the
[pre-removal commit](https://github.com/Farhad-Davaripour/sp_lense/tree/ebaed120835949ef6cbb999d7924ad4d82e770e1).

The canonical Mini checkout is `~/repos/Research4`. Private training state
is `~/repos/Research4/.local/training`; the model files, checkpoint files,
dataset, frozen plans and pinned Python installation live there. The Game and
trainer share `~/repos/Research4/.local/validation/qwen38_shared_v1/inference.lock`.
The new runtime also rejects an active lease or known model worker in the old
`~/repos/sp_lense4/research4` tree.

Before any new run, provision and hash-check the model, dataset and Python
environment, then write a locally reviewed
`.local/training/mini_runtime/CUTOVER_RECEIPT.json` with these exact fields:

```json
{
  "schema": "research4.mini64-training-cutover.v1",
  "status": "qualified_model_free",
  "project": "/Users/fdavaripour/repos/Research4",
  "state_root": "/Users/fdavaripour/repos/Research4/.local/training",
  "shared_lease": "/Users/fdavaripour/repos/Research4/.local/validation/qwen38_shared_v1/inference.lock",
  "legacy_launch_admission_disabled": true,
  "host_chip": "Apple M5 Pro",
  "physical_memory_bytes": 68719476736,
  "model_manifest_sha256": "e126c678d420b65a2c5157c0bca0a3fb162cad6b96e4a067912418e0959d7461"
}
```

`legacy_launch_admission_disabled` must describe a verified operational
cutover, not an assumption. A separate frozen plan must bind the exact new
source hashes. Draft it with `python -m src.training.game_training_plan` and
check it with `python -m src.training.game_training_launcher --preflight
--plan PATH --plan-sha256 SHA256`. Preflight checks source, input, host,
interpreter, model and lease without starting MLX. `--execute` is a separate
single-use action after protocol review; it has not been run as part of this
reorganization.
