# Research implementation map

The final implementation is grouped by purpose. Duplicate copies embedded in
earlier evidence snapshots and rollout source folders have been consolidated.
Every unique Python and shell source byte sequence from the original published
research archive is retained; controller algorithms and thresholds are unchanged.

| Directory | Purpose |
| --- | --- |
| `frozen_final/sources/` | Final classical-first ADVANCE arbitration and final-evaluation entrypoints |
| `frozen_final/frozen_runner/` | Frozen runtime controllers, policy adapters, action-target training, measurements and tests |
| `cfm_training/` | CFM proposer model, dataset export, trainer and preparation tests |
| `development_repair/` | Accepted classical-first ADVANCE development repair and its tests |
| `reference_helpers/` | Recorded worker, collector and provenance helper source versions |
| `provenance/` | Unique static specifications and technical notes from preceding stages |

Start with [`classical_first_advance.py`](frozen_final/sources/classical_first_advance.py),
[`geometry_screen.py`](frozen_final/frozen_runner/geometry_screen.py),
[`target_model.py`](frozen_final/frozen_runner/target_model.py), and
[`train_cfm.py`](cfm_training/train_cfm.py).

## External experiment artifacts

This is a source publication, not an experiment-result archive. Model weights,
datasets, fitted normalizers/calibration, rollout records and hash indexes stay
in the external original evidence bundles. Historical launchers deliberately
verify those original inputs and their original job-directory layout. Do not
pass this consolidated `research/` directory as an archived experiment job.
Technical package manifests retain their original meanings; missing result
metadata is not fabricated to make archive-bound wrappers appear runnable.

The original full directory snapshot remains available in Git history at
commit `332d310365f662cb6268c25708eb2d6c6ede1176`. The final source remains
bound to numerical source-index SHA256
`dd0e060046e0da07db76507aa65905b099c9de3b290d3c37cf0acf749c912517`.
