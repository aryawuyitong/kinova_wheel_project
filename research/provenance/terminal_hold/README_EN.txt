Prepared terminal active-hold development candidate

Status: literature_reviewed_development_trial_ready_for_user_run
This is a bounded empirical terminal-controller addition. It is not a certified
invariant terminal safe set, a CBF, a CFM policy, or a reproduced predictive
safety-filter algorithm. The monitor/intervention/fallback design has been
reviewed against safety-filter literature. The 6 mm terminal guard remains a
prespecified development engineering choice. Preparation and synthetic tests
are not physical task results; success is determined by the new recorded runs.

One declared change
When the fixed TRAIN mean estimate reports worst-hole depth <=6 mm and normal
lateral/orientation alignment gates pass (2 mm, 2 degrees), latch the currently
observed TCP world pose. Hold that TCP target with the original feedback gains,
near translation cap, rotation cap and root/fixture action conventions. The
6 mm gate is a development reserve: the existing 8 mm native depth limit minus
2 mm. It is not a measured error bound or a held-out-selected threshold.

All nonterminal decisions, candidate order, PPO/action-residual weights, TRAIN
mean grasp, CAD, geometry tolerance and five-fraction nominal screen remain
unchanged. Active-hold candidates require the same known-clear geometry check.
They do not require inward-progress admission because a hold is not insertion.
Rejected hold candidates use checked zero command; unresolved zero remains an
explicit unverified fallback. Native success, actual wheel/grasp and contact
force are never used for entry, target update, action selection or stopping.
All 100 controls and 1000 physics samples are recorded.

Prespecified comparison
Two existing development cases times Classical_terminal_hold/Learned_terminal_hold
=four new real rollouts, each compared against its frozen original recording.
No PPO-only rerun, model retraining or reserved-start execution is included.
Classical recordings are expected to match the original full 100 controls.
Learned recordings must match until the first terminal entry; original saved
data predict entries97/100. Every success or task failure is preserved.

User-run entry points for the reviewed development comparison
run_terminal_hold_trial.sh --project-dir PROJECT --baseline-run BASELINE \
  --action-audit-job ACTION_AUDIT
Uses /home/yitongw/.venvs/kinova-wheel/bin/python and starts actual simulation
only when the user explicitly runs the script. No ROS/RViz launch is required.
The existing interactive viewer will not automatically show a new rollout.

Expected markers
TERMINAL_HOLD_TRIAL_DIRECTORY
TERMINAL_HOLD_PROGRESS
TERMINAL_HOLD_TRIAL_COMPARISON
TERMINAL_HOLD_TRIAL_FINISHED

Results
runs/diagnostics/terminal-hold-trial.<unique>/ contains raw action/pose/physics/
geometry logs, comparisons, baseline reference files and source hashes.
Pointer: runs/diagnostics/LATEST_TERMINAL_HOLD_TRIAL_JOB.txt
MAC verifier/downloader retain full evidence and a separate presentation copy.
No video is automatically recorded. Later actual-state replay must bind the
new source run and preserve failure outcomes; existing videos describe old runs.
