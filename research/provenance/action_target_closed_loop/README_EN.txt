Shared action-target closed-loop development comparison

Purpose
Test the selected new 84D-history to absolute-arm6 target model under both frozen
PPO and frozen CFM proposals. The new component replaces the previous residual
network. Keep the calibration, finite nominal geometry check, candidate order,
approach progress guard, fallback, terminal hold and 100-control budget fixed.
Do not run another training search or reserved initial states in this package.

Fixed four-run matrix
val_combined_neg: PPO_action_target, CFM_action_target
val_combined_pos: PPO_action_target, CFM_action_target
All attempted outcomes, including task failures, are retained.

Selected offline evidence
300 TRAIN rows from 3 eligible teacher families; 200 DEV rows from 2 families.
No duplicated proposer-conditioned labels. Normalization and baselines fit TRAIN.
TRAIN MSE: mean 0.0107454363; ridge 0.00196547187; target 0.000402121314.
DEV MSE: mean 0.0111269627; ridge 0.00207279477; target 0.00127511693.
DEV reduction: 88.54 percent versus mean; 38.48 percent versus ridge.
Use best epoch 520, not epoch 1000. No prediction clipping occurred offline.
These saved-state errors do not establish insertion or force safety.

Input/output contract
The wrapper receives the existing 90 causal features. The neural model sees
only the first 84 history features; its last 6 current-proposal values are excluded.
The model predicts an absolute normalized arm6 target g(history84).
Adapter residual = clip(g, -1, 1) - current_proposal6.
Do not clip this residual: its coordinates may reach -2 or +2.
The existing controller builds clip(proposal6 + residual6, -1, 1), then applies
its unchanged checks/candidate ordering. PPO/CFM still propose at every control.
This learned-candidate-priority controller is not a minimal-intervention filter.
Current-proposal invariance at equal history does not solve history distribution
shift or imply identical full closed-loop PPO and CFM trajectories.
Arm6 are normalized; gripper7 remains native radians [0,0.8] with the unchanged
environment closure override. Simulator object pose, grasp/native success and
force are recorded only for evaluation; they are not runtime control inputs.

Pinned sources
New training archive: action-target-training.xkim9b6y, 57 indexed files.
Previous runtime archive: far-progress-guard.lgvofh8c, 1271 indexed files.
The runner verifies both archives and stages full copies in each fresh job.
New checkpoint SHA256:
799d0c4e394e6bbb3b5f53d41d9f30232ba8119592bdac22c57d8f62adf380b4
New dataset SHA256:
43852d9a97deb5d08babaa23e7cafd83252db212b6bcf2384d9efae5cbfd9b7a

Run on the new machine in VS Code Terminal 1
bash run_action_target_closed_loop.sh --project-dir PROJECT   --action-target-job PROJECT/runs/diagnostics/action-target-training.xkim9b6y   --far-guard-job PROJECT/runs/diagnostics/far-progress-guard.lgvofh8c
The shell wrapper selects the existing kinova-wheel Python environment.
ROS and VNC are not required. The job does not update an existing RViz viewer.
The successful end marker is ACTION_TARGET_CLOSED_LOOP_FINISHED.
Completion means four valid recordings, not that insertion necessarily succeeded.
The saved development_acceptance_passed flag separately reports all four outcomes.

Evidence saved
Remote fresh folder: PROJECT/runs/diagnostics/action-target-closed-loop.RANDOM
Pointer: PROJECT/runs/diagnostics/LATEST_ACTION_TARGET_CLOSED_LOOP_JOB.txt
Summary: action_target_closed_loop_comparison.json
Paired metrics: paired_metrics.csv; per-case curves: cases/CASE/curves.csv.
Each rollout: reset, run configuration, native observations/proposals, actually
executed actions, 100 learned target/residual records, 1000 raw physics samples,
1001 reference geometry states, runtime decisions and complete source files.
Old PPO/CFM methods are comparisons from hash-bound saved development records.
New weights change the method, so exact old action-prefix reproduction is not
required. Initial conditions, actual model identity and CFM noise schedule are.

Empirical development target
At control 100: existing native insertion predicate true, sampled overlap <=
0.001 mm3 throughout, no unknown geometry, grip retained without loss, no late
stall. Report hub and leg net forces and their complete available sampling.
The stricter combined development flag additionally requires zero recorded net
hub/leg force, following the existing terminal-hold target. This is not a
hardware damage limit, continuous-contact guarantee, robust certificate or proof
about arbitrary initial states. Stopping without insertion is a task failure.

Mac backup
After the job finishes, run bash download_action_target_closed_loop.sh on Mac M1.
It reads a completed remote pointer, copies a fresh full archive, checks all
hashes, independently recomputes saved measurements and verifies all 400 learned
target/proposal/residual records. It uses stdlib only; no NN or physics runs.
Marker: MAC_ACTION_TARGET_CLOSED_LOOP_BACKUP_OK.
Category: Desktop/11785/kinova-final-evidence-2026-11-27/runtime-action-target-closed-loop.
Presentation copies are separate from the full evidence archive.
No new motion video is generated here. Record/replay these exact verified runs
in the next evidence step; do not label an older controller video as this model.

Preparation scope
Source hashes and saved arithmetic can be checked locally. Only synthetic model
and interface tests are run during preparation. The user starts the four actual
closed-loop simulations. No real checkpoint inference or physics was run while
preparing this package.
