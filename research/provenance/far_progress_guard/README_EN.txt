Far-field learned-candidate progress guard

Why this repair
The four CFM development recordings are valid, but none completes insertion.
The frozen PPO-trained residual is accepted at every control far from the hub,
where collision-free geometry does not enforce task progress. Recorded CFM
proposals are repeatedly changed from inward motion to outward/lateral motion.
The existing successful PPO filter result remains valid.

One change
Only in the current ppo approach phase, after unchanged nominal geometry
accepts a far learned candidate with alignment_release=False, require predicted
inward motion at least minimum_release_inward_mm from the
existing frozen configuration (0.1 mm). Candidate order, all model weights,
calibration, original proposal checks, classical fallback, near-field rules and
terminal active hold remain unchanged. Align/advance/retreat phases are exempt,
even when the object is far away. Checked-zero fallback and terminal hold
are not subjected to an insertion-progress requirement.

Evidence before simulation
Audit the two successful PPO references and two failed filtered CFM references
using their saved runtime states and nominal predicted endpoints. All 41
relevant selected PPO actions pass the extra condition. The failed CFM traces
have 46/47 selected candidates rejected, starting at control 12 in both cases.
This supports a narrowly scoped development repair and a preservation check;
it does not predict that a changed CFM trajectory will necessarily insert.

User operation
Mac M1 uploads the checked package. VS Code Terminal 1 manually runs the offline
audit followed by four filtered development rollouts: two PPO and two CFM.
Previously verified unfiltered comparisons are reused without further motion.
All runs use 100 controls. No policy training, fitting, new initial-condition
collection or reserved final tests occur. Existing evidence is not overwritten.

Acceptance
Check complete recordings and input isolation, full PPO action/state
reproduction, then final insertion, sampled reference geometry, measured
hub/leg net forces, grasp retention and late stalling for CFM. A rollout that
stops without inserting remains a failure. Do not open the final test set if
this development repair does not pass task acceptance.

Evidence and presentation
Save raw actions, states, force samples, geometry including unknowns, source
bindings, comparisons and offline audit. The Mac backup verifier independently
checks saved measurements and creates a separate presentation copy. Headless
simulation is not automatically displayed in the existing RViz window. No
robot-motion video is produced here; later recordings must replay the exact
new joint/object trajectories.

Scope
This is an empirical point-estimate filter with a task-progress guard, not a
formal robust, continuous-time or hardware safety certificate. The progress
threshold is a nominal commanded-motion prediction, not measured force or
actual future wheel motion. The new guard is a declared method version; the
previous frozen method and its successes/failures are preserved as references.
