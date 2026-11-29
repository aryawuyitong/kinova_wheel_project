Proposal-independent learned action target: one offline model repair

Current result
The previous approach-progress guard preserves both successful PPO rollouts
exactly. CFM matches its old trajectory through control 11 and first changes
at control 12, but both CFM runs still fail insertion and stall. An axial-only
requirement does not prevent harmful lateral corrections. Keep the final test
starts unopened. Existing successful PPO evidence remains a valid reference.

One structural change
The old neural network takes 90 features, including the current policy's six
arm proposals, and predicts a residual trained relative to PPO. The new neural
network takes only the first 84 causal history features and predicts the
absolute six-arm teacher action. The runtime adapter computes:
  bounded_target = clip(g(history84), -1, 1)
  residual = bounded_target - current_proposal
  corrected_candidate = clip(current_proposal + residual, -1, 1)
The residual itself is never clipped: it may lie in [-2,2]. For identical
history, the corrected candidate is independent of the current proposal up to
floating-point rounding. This prevents a PPO-conditioned residual from being
added to a different proposer without the correct algebraic reference.

Scope of the learned component
This is a learned corrected-action candidate for the filter, not a new PPO or
CFM policy. The candidate must still pass the declared geometry/phase checks
before execution. This offline package does not install a runtime controller,
change guard thresholds, execute robot motion, or validate closed-loop success.
History/state distribution shift remains possible despite proposal invariance.
The existing candidate-priority implementation is not a minimal-intervention
claim; unchanged-proposal and intervention counts must remain reported.

Inputs and supervision
Each of three histories has fixture TCP pose7, joints13, previous actual arm6,
and two validity masks. The current proposal is excluded from the neural
input and is used only in explicit residual subtraction. No live wheel truth,
contact force, success label, case ID, future state or current executed action
is a neural feature. Ground-truth teacher information is offline supervision.

Data and training
Reuse the existing eligible300TRAIN rows from three successful teacher
families and200development rows from two separate families. Do not duplicate
rows as if they were new starts. All eight original training trajectories,
including five task failures, remain preserved for diagnostics/uncertainty;
failed demonstrations are not silently relabeled as successful teachers.
TRAIN alone fits family-balanced normalization, baselines and optimizer steps.
Development labels select a checkpoint under one fixed recipe. The new model
is84 ->32Tanh ->32Tanh ->6,3974parameters,CPU1thread,seed785,1000epochs,
batch64,AdamW. Mean and ridge baselines use the same84D inputs; ridge lambda
is fixed at1.0 as in the earlier residual-component comparison.

User operation
Upload the ZIP/checksum from Mac M1. Verify/extract in remote VS Code Terminal
1 and run run_action_target_training.sh with the project, teacher and current
far-guard job paths. This runs export then CPU training only. No GPU physics,
new policy rollout, held-out test, video or RViz update is expected.

Saved evidence
A fresh action-target-training.<unique> folder contains dataset/,training/,
logs/,sources/ and bound source_far_guard/ context. Dataset/source_teacher/
contains a hash-bound subset of the original742-file archive, including raw
teacher action logs. Predictions, train-only normalization, baseline parameters,
learning curves, checkpoints and source hashes are saved. The Mac backup tool
independently verifies data/labels/splits/normalization and prediction arithmetic
without loading neural tensors. A separate presentation copy is produced.

Next acceptance
Review model fit against mean/linear baselines and the proposal-independent
adapter contract first. Then run exactly two PPO and two CFM filtered
closed-loop development cases with the new model and existing checks. The new
weights are not expected to reproduce old PPO actions exactly; compare task
success and safety metrics instead. Only after development task acceptance
freeze the final method and evaluate the predeclared new starts. Do not infer
insertion, uncertainty-range robustness or hardware safety from offline MSE.
