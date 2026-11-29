Frozen classical-first advance final evaluation

Purpose
Run one fixed twelve-trial evaluation after the accepted two-rollout repair.
There are two genuinely new initial-condition families and six configurations
per family. Twelve trials do not mean twelve independent initial conditions.

Configurations
PPO_only
PPO_classical_filter
PPO_learned_filter
CFM_only
CFM_classical_filter
CFM_learned_filter

Classical and learned filtered configurations share the accepted classical-first
ADVANCE arbitration, calibration, nominal final checks, terminal behavior and
110-control budget. The classical configuration has no learned action target.
The learned configuration uses the frozen action target during the original
proposal/correction selection outside ADVANCE. Model evaluations and executed
learned actions are counted separately. Unfiltered configurations remain
unfiltered. No model training or physics modification is included.

Source binding
Accepted development repair: classical-first-advance.q7xg5niq
Accepted repair index SHA256:
c70ced7dc1489dc426a4c70294de34a3f51eb3b873accab5fecaf88aa55b3b48
Historical R2 evaluation: action-target-final.e4uee511
Historical R2 index SHA256:
50fb880f7f1879215d42d033827c85f22eb734c0419b5cba89c5bc21d42460db
Predeclared final plan SHA256:
121adb15602fc4801749ee020def299cb2f46814fca97b1edcf30ed5bae53d8d

Execution
Upload the ZIP and checksum from Mac Terminal M1. Verify and extract the ZIP in
VS Code Terminal1 on yitongw@172.26.79.185. Then run:

bash run_frozen_final.sh \
  --project-dir /home/yitongw/kinova-work/kinova_wheel_project \
  --repair-job /home/yitongw/kinova-work/kinova_wheel_project/runs/diagnostics/classical-first-advance.q7xg5niq \
  --r2-job /home/yitongw/kinova-work/kinova_wheel_project/runs/diagnostics/action-target-final.e4uee511

The method, models and plan are frozen before the first new physics rollout.
Expected markers: FROZEN_FINAL_METHOD_FROZEN, FROZEN_FINAL_CASE_COMPLETE and
FROZEN_FINAL_COMPARISON. No target outcome is assumed. Task failures are retained;
there is no automatic retry, fitting, case replacement or parameter search.

Remote output
runs/diagnostics/classical-first-final.<unique suffix>/
Pointer: runs/diagnostics/LATEST_CLASSICAL_FIRST_FINAL_JOB.txt
Main table: paired_metrics.csv
Main summary: frozen_final_comparison.json
Raw controls, poses, physics samples and geometry: cases/<case>/rollouts/<method>/
Pre-run freeze: frozen_method/
Figures, PDF copies and numerical curve exports: report_assets/
Integrity index: classical_first_final_files.sha256

Backup
After FROZEN_FINAL_COMPARISON reports completion, run download_frozen_final.sh
in Mac Terminal M1. The verifier uses saved-data arithmetic and file hashes;
it does not run models, CAD or physics on the Mac. It independently checks
canonical force norms/integrals, complete sampled geometry, insertion, grip,
stalling, runtime input/execution binding, reset matching, model variants,
common CFM sampling noise and frozen source copies.

Expected backup marker: MAC_CLASSICAL_FIRST_FINAL_BACKUP_OK
Mac folder:
/Users/arshwu/Desktop/11785/kinova-final-evidence-2026-11-27/runtime-classical-first-final/
Pointers: LATEST_VERIFIED_FROZEN_FINAL.txt, LATEST_PRESENTATION_FROZEN_FINAL.txt

Interpretation
Report native insertion, sampled CAD overlap, unknown geometry, hub/leg force,
force integral, grasp retention and late stalling separately. Unknown geometry
is not zero. Zero recorded net contact force is a simulation measurement, not
a hardware damage threshold. No continuous-time, formal or population-wide
safety guarantee is claimed. Fixed training-mean grasp calibration and finite
nominal geometry screening remain declared limitations.

This numerical evaluation generates four figure pairs and raw curve tables.
It does not generate a new robot-motion video or update an existing RViz viewer.
Record source-bound saved-state replay only after numerical backup verification.
Keep historical R2 videos and repaired final-version videos in separate folders.
