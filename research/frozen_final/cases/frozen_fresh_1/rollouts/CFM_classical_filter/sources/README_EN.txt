R2 logging-only correction
The first final attempt action-target-final.jx3ux3by stopped after one completed
PPO_only rollout because the classical controller diagnostic version field was
supplied twice to a log dictionary. The failure occurred before that classical
trial's first physics step. R2 merges diagnostics safely; action computation,
weights, checks, thresholds and all24 planned conditions/methods are unchanged.
The interrupted directory is left intact. Start a fresh full batch for consistent
recordings and freeze the corrected recorder code before its first trial. Do not
count the interrupted attempt as a completed final comparison. See repair_notes_EN.json.

Frozen action-target final evaluation on four fresh initial conditions

Accepted development result
The110-control sensitivity completed4/4 native insertions, retained to the end.
First100 physical/action prefixes reproduced. All four had1101 known geometry
states, no above0.001mm3 sampled overlap, zero recorded hub/leg net force, no late
stall, no retreat and no confirmed grasp loss. The original100-control failures
remain reported in the accepted source archive. Native success is not zero-gap
seating; actual final lateral errors ranged1.288 to2.728mm. The2mm admission gate
uses an estimate and is not a proven bound on the actual wheel.

Frozen source
Remote archive: action-target-horizon.e4_38bs5
Index: action_target_horizon_files.sha256
SHA256:19b41a8fd4a30bea9ce46356741e750a30837c678e5fb43254143b67bdacbfcf
Indexed files:2443. This package verifies it before and after all trials.

One fixed final matrix
Four new near-nominal combined perturbations times six configurations=24 trials.
For each frozen proposal policy(PPO and CFM), compare:
1. Unfiltered native proposals.
2. The same classical filter without the learned correction component.
3. The accepted learned filter.
Every configuration has110 controls with no outcome-dependent early stopping.
PPO/CFM weights, action-target weights, calibration, controller gains, candidate
order, nominal geometry, fallback and terminal hold remain fixed. The existing
6mm estimated terminal latch and8mm native depth limit are unchanged.
The classical variant still uses the declared neural proposal policy; only the
learned correction component is absent. This is a component ablation, not a
claim that every part of the classical branch is non-neural.

New initial conditions
Read final_test_plan.json. Four sign-balanced combined offsets/rotations/layout
changes are fixed before outcomes. Their reset parameter tuples differ from all
8 training,2 development and4 historically exposed test conditions. The old test
conditions are not relabeled as fresh. Historical plan bytes are included as
historical_teacher_plan.json and bound by their original SHA256.
Each case must reproduce the same measured reset across all six configurations.
The four realized initial states must also differ, not merely their seed labels.
The four starts are predefined near-nominal conditions, not a random sample of
all possible insertion tasks or a certified robustness envelope.

Freeze before physics
The runner writes frozen_method/method_freeze.json, concrete model checkpoints,
normalization, calibration, source code, runtime contract, final plan and
freeze_files.sha256 before the first new trial. Its printed marker is:
ACTION_TARGET_METHOD_FROZEN
The24 trials then run once each. No automatic fitting, parameter changes,
condition replacement or favorable-outcome selection is permitted.
A stopped or timed-out rollout without insertion remains a task failure.

Runtime contract
Proposal policies receive only their native fixture-relative TCP pose7.
The filter receives causal TCP/joint/previous actual-arm histories and the
current proposal. The learned model sees only history84, predicts absolute arm6,
and returns bounded-target minus current proposal without residual clipping.
Only learned variants evaluate this target model(110 times each;880 total).
The native gripper coordinate remains unchanged, including the existing physical
closure override. Simulator wheel pose, force, grasp and native success are
recorded for evaluation, not supplied to action selection or stopping.
A fixed fixture is calibrated before motion from the first TCP-world and native
TCP-in-fixture observations, shared across the six configurations in that case.
The filter retains learned-first candidate priority; it is not a minimum-change
projection and not every intervention is established as a collision necessity.

User execution
Run run_action_target_final.sh in remote VS Code Terminal1 with --project-dir and
--development-job PROJECT/runs/diagnostics/action-target-horizon.e4_38bs5.
It uses the existing kinova-wheel Python. ROS/VNC are not required; the current
RViz viewer does not automatically follow this numerical batch.
End marker: ACTION_TARGET_FINAL_FINISHED
A completed batch means24 valid recordings, not that every policy succeeded.

Measurements and evidence
Per trial:110 controls,1100 raw physics samples,1101 reference geometry states.
Record original and executed actions, causal features, candidate checks,
learned targets/residuals, reset state, force/overlap measurements and source code.
Force integral uses0.005s. Late-stall progress uses control90 to110.
Report native final insertion, sampled penetration, contact force and stalling,
plus grip, terminal success streaks and intervention counts. Unknown geometry
is retained separately. There is no established hardware force-damage limit.

Remote output
PROJECT/runs/diagnostics/action-target-final.RANDOM
Pointer:LATEST_ACTION_TARGET_FINAL_JOB.txt
Summary:action_target_final_comparison.json
Tables:paired_metrics.csv and aggregate_metrics.json
Curves:cases/CASE/curves.csv
Freeze:frozen_method/
Full accepted development source:source_development/
All files indexed by action_target_final_files.sha256.

Mac backup
After completion run download_action_target_final.sh on Mac M1.
It downloads a fresh complete archive, checks hashes and concrete frozen bytes,
independently verifies causal execution and saved measurements, then creates a
separate presentation copy. It uses stdlib only and starts no model or physics.
Marker:MAC_ACTION_TARGET_FINAL_BACKUP_OK
Category:Desktop/11785/kinova-final-evidence-2026-11-27/runtime-action-target-final/
No new motion video is generated here. Replay these exact verified final traces
for the subsequent classified videos and screenshots; do not reuse old-controller
videos as evidence of these final trials.

Preparation scope
Only saved-data arithmetic, source hashes and synthetic interface checks run
while preparing this package. The user starts actual new physics. Four successful
development runs allow this final test; they do not predetermine its outcome or
establish a robust, continuous-collision or hardware safety guarantee.
