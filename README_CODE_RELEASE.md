# Kinova wheel insertion: code release

This publication contains project source, required tracked simulation assets,
static method specifications, tests, and the evaluated frozen implementation.
It excludes trained checkpoints, datasets, raw trajectories, experiment results,
plots, reports, recordings, archives, logs, calibration fits and normalizers.
The source checkout and its experiment directories are not modified.

## Layout

- `kinova_wheel/`, `scripts/`, `tests/`: current project source and required
  runtime assets. The existing top-level build configuration and licenses are
  included. Historical tests may require separately supplied fixtures.
- `runs/diagnostics/*.py`: the nominal helper import closure used by the frozen
  runtime harness. This directory contains code only, not experimental runs.
- `research/frozen_final/`: selected source files from the evaluated final
  archive, preserving their original relative paths. It includes the frozen
  controller, PPO/CFM execution adapters, target and CFM training implementations,
  package tests and permitted static specifications.
- `tools/`: release preparation and independent verification utilities.
- `source_manifest.json`: exact relative file paths, SHA256 values and source
  roles. The manifest excludes itself to avoid a self-referential checksum.

## Environment and external prerequisites

Use the project's compatible Linux simulation environment and a separately
installed ManiSkill/SAPIEN checkout. The project does not vendor those libraries.
Install project code with `python -m pip install -e .` after its external
dependencies are available. Required robot and wheel CAD/texture assets remain
subject to the included project and third-party licenses.

This code-only publication is not a complete archived experiment bundle.
Historical final-evaluation launchers deliberately require the original external
checkpoints, training inputs, calibration/normalization files, evaluation
metadata and hash indexes. Those inputs are not uploaded by these tools.
Consequently, do not assume a fresh clone can reproduce the numerical final
evaluation without separately supplying the original artifacts. Package
manifests in historical source directories describe their original complete
tool packages; excluded progress/result metadata is not fabricated to satisfy
their checks. Use the original immutable experiment bundle when executing those
archive-bound wrappers. No algorithm or safety threshold is changed here.

The direct action-target and CFM trainers accept external `--dataset-dir` and
`--output-dir` arguments. Training data, weights and derived normalization stay
outside this publication. A checkpoint hash in source identifies an external
artifact; it does not distribute that artifact.

## Verification

Run `python -B tools/verify_code_release.py --release-dir .` to check every
published file, exact coverage, artifact exclusions, Python syntax and required
source-module counts. The verifier imports no project code and performs no
model inference, simulation, Git operation or network access. It ignores only a
real top-level `.git/` metadata directory after repository initialization.

The evaluated final source-index identity is:
`dd0e060046e0da07db76507aa65905b099c9de3b290d3c37cf0acf749c912517`.
Every copied archived file was checked against that original index at export.
