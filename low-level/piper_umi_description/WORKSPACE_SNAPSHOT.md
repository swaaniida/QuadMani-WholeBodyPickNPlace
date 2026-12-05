# Workspace source snapshot — 2026-12-05

This directory preserves the corresponding original workspace project under
`low-level/`. Source, configuration, robot assets and available upstream license
notices are retained. Installed environments, authentication files, caches,
recordings and the NVIDIA Isaac Gym SDK are excluded. Where training checkpoints
exist, the last `model_N.pt` per run is selected; intermediate models stay local.

See [publication report](../_workspace-publication/README_KO.md),
[included file hashes](../_workspace-publication/included-files.json) and
[excluded paths and reasons](../_workspace-publication/excluded-paths.json).
This publication did not run training, hardware, camera or inference tests.
Existing absolute server paths may require adjustment in a new checkout.
Git LFS is required for large robot assets and selected policies.
