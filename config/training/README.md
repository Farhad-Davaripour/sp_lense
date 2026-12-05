# Training configuration

`qwen38_shared_adapter_v1.yaml` is the exact-byte Research4 rank-4 setup
recipe carried from the former nested fine-tuning tree. It is historical
configuration evidence, not the selected rank-16 all-64-block Game checkpoint
or authority for a new Mac Mini training run.

New training plans must bind their own model, adapter, dataset, source, runtime,
hardware and checkpoint hashes. Private weights, optimizer state and credentials
remain in ignored local storage.
