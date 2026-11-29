CLASSICAL-FIRST ADVANCE: ONE DEVELOPMENT REPAIR

Question
Does prioritizing the existing checked classical feedback action during the
advance phase remove the exposed CFM contact while preserving PPO insertion?
This is one control-selection change and exactly two new110-control rollouts.

Evidence motivating the change
The independently rechecked PPO geometry sample1005 is below the original
0.001mm3 tolerance. The original R2 UNKNOWN is preserved separately.
CFM contact starts at79, peaks at91, and precedes terminal hold92. During
controls79 through91, measured lateral error has median3.527mm while the
fixed-mean estimate has median1.395mm. Fixed-grasp bias is about2.69mm and
1.97degrees. Large sudden slip at onset is not established by these logs.
Commanded endpoint progress overpredicts measured one-control progress.
The logs do not identify a unique physical contact face.

Exactly one repair
Call the frozen controller once. If it returns a nonterminal advance
decision, compute its existing classical advance action and run the same
existing geometry check used for its classical fallback. Prefer that action
only if its geometry is explicitly known clear. Otherwise retain the complete
original decision. Preserve an already selected classical advance decision.
Approach, alignment, retreat, terminal hold, calibration, neural weights,
physical settings, gains, thresholds, native success and110 controls remain
unchanged. No force or actual wheel pose is supplied to the controller.

The learned target still executes during approach/alignment when admitted.
Execution counts are reported separately from neural evaluation counts.
This is a phase-specific hybrid controller; it is not a minimal-intervention
or formally robust safety filter. A zero-force outcome is not assumed.

Development scope
Reused case: fresh_combined_1 from the already exposed R2 comparison.
New runs: CFM_learned_filter(contact case), PPO_learned_filter(regression).
Original R2 runs are verified references, not rerun physical experiments.
Both source learned runs first enter advance at control44, so physical and
action prefixes through43 must reproduce. The first actual difference is
measured, not imposed. These runs are explicitly NOT independent final tests.

Frozen sources
Final R2 index SHA256:
50fb880f7f1879215d42d033827c85f22eb734c0419b5cba89c5bc21d42460db
Offline closeout index SHA256:
00eb7fb6a5cf898c694ef3aeb3371e014bcc53e5ca42aaa659b5c1193bac27a4
The complete original sources are checked before and after the experiment.
The original R2 numerical results and64 videos are never overwritten.

Execution
Mac M1: verify/upload kinova_classical_first_advance_v1.zip and its SHA256.
VS Code Terminal1: verify, extract to a fresh tools directory, then run:
bash "$KINOVA_TOOLS/run_advance_repair.sh" --project-dir "$KINOVA_PROJECT" --final-job "$KINOVA_PROJECT/runs/diagnostics/action-target-final.e4uee511" --closeout-job "$KINOVA_PROJECT/runs/diagnostics/offline-exception-closeout.j0xk6pn0"
No RViz session is needed. GPU0 must have at least6144MiB free. Other users'
processes are not stopped. No training, automatic retry or threshold sweep runs.

Expected output
ADVANCE_REPAIR_SOURCE_VERIFICATION_STARTED
CLASSICAL_FIRST_ADVANCE_DIRECTORY: .../classical-first-advance.SUFFIX
ADVANCE_REPAIR_RESET_BOUND ... role=development_repair held_out_test=False
FINAL_EVALUATION_PROGRESS ... control=20 ... control=110
ADVANCE_REPAIR_CASE_COMPLETE ...
CLASSICAL_FIRST_ADVANCE_COMPARISON {...}
Both success and failure results are preserved. Completion is not acceptance.

Acceptance
The prefixes through43 reproduce and the reset/protocol are matched.
CFM inserts at110 with all geometric samples known and below tolerance,
zero measured hub/leg net force, retained grasp and no late stalling.
PPO retains insertion under the same criteria.
Learned approach/alignment executions and advance overrides are quantified.
No outcome-dependent rerun or increased budget is performed automatically.
If accepted, freeze this version and use genuinely new initial conditions for
the next final evaluation. These two exposed runs alone do not prove that.

Output layout
advance_repair_comparison.json: reference/repair metrics, prefixes, counts.
paired_metrics.csv: four rows(two old references and two new repairs).
cases/fresh_combined_1/rollouts/METHOD/: all110-control recordings and1101
  reference-geometry states, raw forces, actions, model and runtime logs.
source_reference/: exact original R2 reference recordings.
source_development/: exact staged model/calibration provenance.
frozen_runner/: unchanged hash-bound original runner files.
repair_freeze/: new repair code/specification and declarations frozen before
  the first new physical step.
sources/: the complete tool package used.
report_assets/: two PNG/PDF comparison figures.
classical_first_advance_files.sha256: complete output integrity index.

Backup
On Mac M1 run bash download_advance_repair.sh from this tool folder.
Expected marker: MAC_CLASSICAL_FIRST_ADVANCE_BACKUP_OK.
Mac category:
/Users/arshwu/Desktop/11785/kinova-final-evidence-2026-11-27/runtime-classical-first-advance/
The verifier checks source hashes, original/repair metrics, actual execution,
causal histories, frozen model IDs, all110 seeded CFM noise draws, geometry
coverage, and the43-control prefix without CAD, inference or simulation.
No new video is generated by this numerical job. If the repair is accepted,
its own saved-state video must be recorded and labeled separately from R2.
