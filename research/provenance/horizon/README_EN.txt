Action-target110-control horizon sensitivity

Decision from the original100-control development comparison
PPO succeeded1/2; CFM0/2. The candidate has not passed at100 controls.
All four retained grasp, had no above-tolerance sampled penetration, no recorded
hub/leg net force, no unknown geometry, no retreat, and no late stall.
The three failed runs advanced on every one of their last20 controls.
They ended at8.294/10.337/9.312mm versus the unchanged8mm native depth limit.
The original1851-file archive has verified SHA256:
1f08f047d2050ca9fba41661d8736cb2aed7b96a69852de35afe9a054e2279b9

One fixed question
Does the frozen candidate complete and maintain insertion with10 additional
controls? Run all four development trials to110, not an outcome-dependent stop.
This adds0.5 simulated seconds at20Hz. No model, calibration, threshold, candidate
ordering, geometry check, fallback, action scaling or terminal hold behavior is
changed. The original100-control failures remain separately reported. There is
no claim that additional controls have already succeeded.

Fixed four-run matrix
val_combined_neg: PPO_action_target and CFM_action_target
val_combined_pos: PPO_action_target and CFM_action_target
Use the identical selected epoch520 absolute-action target checkpoint799d0c4e...
with the unchanged PPO and CFM proposal policies. Both propose110 times.
The neural model receives history84 only; target minus current proposal is not
clipped before reconstruction. All440 targets and actual executions are logged.

Implementation scope
Original controller/helper files remain byte-exact and are preflight-checked.
A new instance-only Session retimes existing100-control time-limit wrappers to110
before reset; the global environment registration is unchanged. New explicit
step/finalization and execution bridge copies extend only duration accounting.
The new CFM actor wrapper extends only its sequential upper budget guard; Euler
integration, normalization and seeded noise functions remain unchanged.
The frozen terminal specification retains its archived control_budget100 label;
effective_terminal_control_budget110 explicitly describes this sensitivity.
Terminal entry remains estimated depth<=6mm and existing alignment gates.

Prefix acceptance
All first100 commanded actions, observations, causal histories, learned outputs,
physical poses, joints and evaluation flags must reproduce their archived run.
Pose/action component tolerance is2e-6; force component tolerance is0.001N.
Only done/native_truncated budget flags differ at100 as explicitly declared.
CFM seeds/noise follow the same schedule through100, then101 to110.
A changed prefix aborts completion and preserves diagnostics.

Measurements
Per new trial:110 controls,1100 raw physics samples,1101 geometry states.
Force integrals use canonical0.005s. Late progress consistently uses the last20
controls, from90 to110; it is labeled axial_advance_controls_91_110_mm.
Original100 native success/depth and the original complete metrics are retained.
No unknown geometry is silently treated as clear.

User execution
On the remote machine in VS Code Terminal1:
bash run_action_target_horizon.sh --project-dir PROJECT   --closed-loop-job PROJECT/runs/diagnostics/action-target-closed-loop._jxdqa4a
The wrapper uses the existing kinova-wheel environment. ROS/VNC are not needed.
An existing RViz window is not connected to this numerical simulation.

Saved output
Fresh remote prefix: PROJECT/runs/diagnostics/action-target-horizon.RANDOM
Pointer: PROJECT/runs/diagnostics/LATEST_ACTION_TARGET_HORIZON_JOB.txt
Summary: action_target_horizon_comparison.json
Table: paired_metrics.csv
Curves: cases/CASE/curves.csv
Full source_closed_loop archive, raw recordings, decisions, targets and code
are indexed in action_target_horizon_files.sha256.
Expected end marker: ACTION_TARGET_HORIZON_FINISHED.
A completed recording can contain task failures. Read the separate
 development_acceptance_at110_passed outcome; completion is not success.

Mac backup
Run bash download_action_target_horizon.sh on Mac M1 after completion.
It independently verifies all saved data using stdlib only and writes fresh
full-evidence and presentation-copy categories under:
Desktop/11785/kinova-final-evidence-2026-11-27/runtime-action-target-horizon/
Expected marker: MAC_ACTION_TARGET_HORIZON_BACKUP_OK.
No motion video is generated. Replay these exact verified new trajectories for
subsequent videos/screenshots; do not relabel an older model's video.

Next decision
If all four meet insertion/grip/sampled-geometry/stall criteria and the existing
zero-recorded-net-contact development target at110, freeze this explicitly
labeled110-control protocol before opening new test conditions. All competing
methods must receive the same110 budget. Do not compare a filtered110 outcome
against an unfiltered100 outcome as a matched final comparison.
If not, retain the measurements; do not mark the candidate accepted or consume
new test starts to find a favorable result. Do not run an automatic horizon or
threshold search. No final held-out trials, training or real NN inference were
run while this package was prepared. Zero sampled net force/overlap is an
empirical simulation observation, not a hardware force limit or robust guarantee.
