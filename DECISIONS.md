2026-12-08 — Rebuild unmarked merged outputs on the first scoring run because older files cannot establish whether rare and common were scored together. Metrics-only runs can still read existing results.

2026-12-08 — Use score-file modification times to detect stale classifiers and ensembles. Hashing every HDF5 file on each rerun would require reading all score data.
