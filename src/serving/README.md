# Mini serving source

`mini_case_endpoint.py` is a new versioned source contract for the 64 GiB
Mac Mini. A future Game plan must pin this exact source hash and a fresh
endpoint specification. Frozen prior endpoint and Game plan bytes remain in
`provenance/source` and `catalog`; moving the files does not change which
source produced those runs.

Use `python -m src.serving.mini_case_endpoint --validate-spec --spec PATH
--spec-sha256 SHA256` on the local checkout to check a proposed specification
without loading the model. On the Mini, replace `--validate-spec` with
`--preflight`; this additionally requires the reviewed cutover receipt,
model/adapter bytes, pinned interpreter, idle shared lease and correct host.
`--serve` is the only path that loads MLX, and it creates a single owned
worker and release receipt. No future run is scientifically equivalent to an
old one until its own generation parity and protocol checks pass.
