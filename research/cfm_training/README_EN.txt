Freeze the accepted development filter and start the CFM proposer

Purpose
Preserve the successful terminal-active-hold filter before introducing a second
proposal policy. Then export the existing eligible TRAIN/validation teacher
data and train a new Conditional Flow Matching policy offline. Existing PPO,
action-residual, calibration, terminal gates and geometry are not retrained.

Frozen evidence
Terminal trial: 355 files, two learned development insertions with retained
grasp, zero above-tolerance sampled reference overlap, no unknown geometry,
zero measured hub/leg net contact force and no late stall.
The training-mean comparison has 307 files; the action audit has 21 files.
Every original source index and file is verified before and after the freeze.
Checkpoints, filter code, calibration, terminal specification and descriptive
evidence are copied to a new freeze folder. No source is overwritten, no project
permissions are changed, and no Git operation is performed.

Policy interface
PPO and CFM each receive the same seven-dimensional native TCP observation in
fixture coordinates. CFM predicts an absolute seven-dimensional normalized
wrapper action, including the gripper coordinate. It does not consume a PPO
proposal or output a PPO residual. Flow time/noisy-action variables belong to
the CFM generative process, not extra observed simulator information.
The existing environment forces the gripper closed; predicting its seventh
wrapper coordinate does not demonstrate learned physical grasp control.
The frozen filter retains its own declared observable history when later
applied to either proposal policy.

Training data
Use only the already separated eligible teacher training trajectories for fit
and validation trajectories for selection/diagnostics. The new successful
terminal development trajectories are frozen evidence, not additional CFM
training targets. No reserved test starts are executed or read for fitting.
Actual source counts and exclusions remain in the dataset manifest; the small
data volume is reported rather than treated as generalization evidence.

User operation
Mac M1 uploads the ZIP/checksum. Remote VS Code Terminal 1 verifies and extracts
into a fresh tools directory, then manually runs run_cfm_start.sh --project-dir
/home/yitongw/kinova-work/kinova_wheel_project. The wrapper stages a fresh
cfm-policy-start.<unique> job and runs freeze -> data export -> CFM training.
CUDA training starts only when the user runs the wrapper. This pipeline does
not create a physics scene, execute robot controls or start RViz.

Expected markers
METHOD_FREEZE_COMPLETE
CFM_POLICY_DATA_EXPORT
CFM_POLICY_TRAINING_COMPLETE
CFM_POLICY_START_COMPLETE

Evidence
Remote: runs/diagnostics/cfm-policy-start.<unique>/
  freeze/   source bindings, immutable method manifest/code/models
  dataset/  TRAIN/validation arrays, row index and TRAIN-only normalization
  training/ new CFM checkpoint, metrics and offline predictions
  logs/     exact output for each stage
  sources/  the tools actually used
Pointer: runs/diagnostics/LATEST_CFM_POLICY_START_JOB.txt
Mac full evidence and separate presentation copies are retained by the downloader.

Limits
The accepted filter result is a two-development-start empirical result with
finite nominal geometry, not a robust-range or hardware safety certificate.
The negative final actual lateral error is about 2.467 mm. The 2 mm gate is an
estimated-state admission gate; the existing native success criterion was not
changed to impose a new actual-state 2 mm criterion. Terminal hold lasted only
four negative-case controls and one positive-case control. This demonstrates
budget-end retention, not long-duration stability or zero-gap full seating.
CFM offline training does not establish CFM insertion success. Its closed-loop
unfiltered/filtered matched evaluation is a later explicitly planned step.
No new robot-motion video is expected here because no robot motion occurs.
