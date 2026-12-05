# Research4 dashboard

This local, read-only viewer displays saved training and Game evidence. From
the repository root, run `python -m src.dashboard.server` to serve it on
`127.0.0.1:8768` (or set `RESEARCH4_DASHBOARD_PORT`).

The dashboard reads current ignored state and the preserved historical archive
through the maintained path resolver. It does not start a model or training
run. Its historical Mac Studio card is retired; new local compute uses the
64 GiB Mac Mini under separately frozen plans.
