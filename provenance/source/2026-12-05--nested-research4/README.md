# Frozen Research4 source

This folder preserves the exact bytes of 83 source files formerly under
`research4/mac_studio/`. They include the rank-16 checkpoint's source closure
and the endpoint versions named in historical Game plans. The folder date marks
this repository reorganization, not a training or evaluation run.

A separate SHA-bound Qwen spending helper was copied from the superseded local
source tree because it was absent from the merged nested tree. Its origin and
hash are recorded in [EXTERNAL_SOURCE_ORIGINS.json](EXTERNAL_SOURCE_ORIGINS.json);
it is not one of the 114 entries in the relocation manifest.

The [source relocation manifest](../../../catalog/source_relocations/2026-12-05--nested-research4-v1.json)
maps each original logical path to its preserved path and SHA-256 hash. Historical
receipts keep their original path and hash. New Mini work uses separately
qualified source and newly frozen plans under `src/training/` and
`src/serving/`.
