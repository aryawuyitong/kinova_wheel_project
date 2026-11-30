<h1 align="center">Kinova Wheel Insertion</h1>

<p align="center">
  <a href="#method"><img src="https://img.shields.io/badge/CONTROL-Post--training%20filter-0F766E?style=flat-square" alt="Post-training filter" /></a>
  <a href="#architecture"><img src="https://img.shields.io/badge/POLICIES-PPO%20%2B%20CFM-5264AE?style=flat-square" alt="PPO and CFM" /></a>
  <a href="#getting-started"><img src="https://img.shields.io/badge/PYTHON-3.11-345779?style=flat-square" alt="Python 3.11" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-Apache%202.0-64748B?style=flat-square" alt="Apache 2.0 license" /></a>
</p>

<p align="center">
  <b>Frozen policies. Runtime action correction. Measured insertion outcomes.</b><br />
  A simulation study of precision wheel insertion with a Kinova Gen3 and Robotiq gripper.
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#method">Method</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#results">Results</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="#repository-map">Code map</a>
</p>

## Overview

This project adds a **post-training runtime safety filter** to a gripper-held wheel insertion task. A frozen **Proximal Policy Optimization (PPO)** or **Conditional Flow Matching (CFM)** policy proposes an action. The filter evaluates candidate actions using runtime observations, a fixed grasp calibration and nominal CAD geometry, then selects an action for execution.

The study compares **unfiltered**, **classical-filtered** and **learned-filtered** execution under matched initial conditions. It measures task completion, geometric penetration, contact force and late stalling together: stopping before insertion remains a task failure.

| Policy layer | Runtime layer | Evaluation layer |
| :--- | :--- | :--- |
| Frozen PPO or CFM proposer | Classical correction, optional learned action target, shared checks and fallback | Insertion, sampled CAD overlap, pair-net contact force and stalling |

<table>
  <thead>
    <tr>
      <th align="center">PPO + classical filter</th>
      <th align="center">CFM + classical filter</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td width="50%"><img src="docs/assets/insertion-ppo-oblique.gif" alt="Complete PPO plus classical post-training filter insertion replay, controls 0 through 110, oblique view at 0.25x simulation speed" width="100%" /></td>
      <td width="50%"><img src="docs/assets/insertion-oblique.gif" alt="Complete CFM plus classical post-training filter insertion replay, controls 0 through 110, oblique view at 0.25x simulation speed" width="100%" /></td>
    </tr>
    <tr>
      <td align="center"><b>0.25× simulation speed</b> · Complete controls 0–110</td>
      <td align="center"><b>0.25× simulation speed</b> · Complete controls 0–110</td>
    </tr>
  </tbody>
</table>

*Complete insertion replays from the frozen final evaluation: **PPO + classical filter** (left) and **CFM + classical filter** (right), matched `frozen_fresh_1` start and oblique camera. Each looping GIF retains all **111 recorded control states (0–110)**: **22.2 seconds at 0.25× simulation speed**, representing 5.5 seconds of simulation. Both rollouts insert with retained grasp, zero recorded wheel/hub and wheel/leg net contact force, and no above-tolerance sampled CAD intersection. RViz visualizes recorded simulation states; numerical outcomes come from the saved physics and geometry records. The GIFs loop independently; the per-frame control labels identify corresponding states.*

### Without vs. classical filter

Each comparison pairs **unfiltered execution (left)** with the **classical runtime filter (right)**. The panels use the **same actual initial state** (`frozen_fresh_1`), **oblique camera**, frozen proposer checkpoint and 110-control budget. Each is a **single synchronized GIF** with all **111 control states (0–110)** aligned by control index: **22.2 seconds at 0.25× simulation speed**. This compares the full runtime wrapper, including its additional robot-state inputs and fixed calibration.

#### PPO: unfiltered vs. classical filter

<img src="docs/assets/ppo-without-vs-classical.gif" alt="Synchronized full PPO comparison: without filter on the left and with classical filter on the right, same initial state and oblique camera, complete controls 0 through 110 at 0.25x simulation speed" width="100%" />

**Recorded outcome on this start:** unfiltered PPO does not insert, stalls late, and records a **529.29 N** peak wheel/hub net contact force; PPO with the classical filter **inserts**, has **zero recorded wheel/hub and wheel/leg net contact force**, and does not stall.

#### CFM: unfiltered vs. classical filter

<img src="docs/assets/cfm-without-vs-classical.gif" alt="Synchronized full CFM comparison: without filter on the left and with classical filter on the right, same initial state and oblique camera, complete controls 0 through 110 at 0.25x simulation speed" width="100%" />

**Recorded outcome on this start:** unfiltered CFM does not insert, stalls late, and records an **85.02 N** peak wheel/hub net contact force; CFM with the classical filter **inserts**, has **zero recorded wheel/hub and wheel/leg net contact force**, and does not stall.

*Both filtered runs retain the grasp, have complete known sampled geometry, and have no above-tolerance sampled CAD intersection. These are exact saved-state visualizations of the evaluated rollouts; numerical contact and geometry outcomes come from the recorded physics and CAD checks. The paired GIFs show the full wrapper effect on this one matched start, not a general safety guarantee.*

## Method

<img src="docs/assets/method-pipeline.svg" alt="Runtime pipeline from proprioceptive observations and a frozen PPO or CFM proposal through candidate generation, shared checking and arbitration, and executed action; simulator truth is used only for evaluation" width="100%" />

1. **Observe.** Read the TCP pose, robot joint positions and causal history of actually executed commands. Compose the TCP pose with a frozen TRAIN-mean wheel-to-TCP transform to estimate wheel geometry relative to the calibrated fixture.
2. **Propose.** Run the frozen PPO actor or CFM velocity network. The PPO policy supplies the RL component; CFM is a separate imitation-trained proposer.
3. **Construct candidates.** Consider the native/scaled proposal, classical alignment or advance corrections, and the optional learned six-coordinate arm-action target.
4. **Check and arbitrate.** Apply the shared finite nominal geometry screen, alignment/progress logic, fallback and terminal hold. Both filtered variants use **classical-first priority during ADVANCE**.
5. **Execute and record.** Send the selected arm command with the native gripper command and existing closure override. Log the action that was actually executed.

**Decision inputs are separated from evaluation truth.** Actual wheel pose, measured contact forces, native success, grasp flags and future states are not used to choose actions or stop the controller. The final filter uses a fixed grasp point estimate, not a live wheel-pose sensor or a proven uncertainty envelope.

Core implementation: [final controller](research/frozen_final/sources/classical_first_advance.py) · [nominal geometry screen](research/frozen_final/frozen_runner/geometry_screen.py) · [terminal behavior](research/frozen_final/frozen_runner/terminal_hold_controller.py).

## Architecture

<img src="docs/assets/learned-architecture.svg" alt="Learned action-target architecture: three causal 28-dimensional history states form 84 inputs, followed by two 32-unit Tanh layers and six absolute arm-action targets; the current proposal bypasses the network" width="100%" />

| Component | Input → hidden layers → output | Parameters | Role |
| :--- | :--- | ---: | :--- |
| **PPO actor** | `7 → 256 → 256 → 256 → 7`, Tanh hidden layers | 135,438¹ | Frozen RL-trained action proposer |
| **CFM velocity network** | `15 → 64 → 64 → 7`, Tanh hidden layers | 5,639 | Frozen flow-based proposer; 32 Euler steps |
| **Learned action target** | `84 → 32 → 32 → 6`, Tanh hidden layers | **3,974** | Optional bounded absolute arm-action candidate |

¹ Includes 135,431 actor-mean parameters and seven log-standard-deviation parameters. Evaluation uses the deterministic PPO mean.

### Input and output contract

| Interface | Shape | Meaning |
| :--- | :--- | :--- |
| Proposer observation | `7` | Current fixture-relative TCP position in metres and quaternion in `wxyz` order |
| CFM network input | `15` | Observation `7` + flow time `1` + action state `7` |
| One history state | `28` | TCP pose `7` + joint positions `13` + previous executed arm command `6` + validity masks `2` |
| Learned neural input | `84` | Three causal history states; normalized using TRAIN data only |
| Filter wrapper input | `90` | History `84` + current proposer arm command `6`; the proposal **bypasses the neural network** |
| Learned output | `6` | Absolute normalized arm-action target, bounded to `[-1, 1]` |
| Executed action | `7` | Selected arm command `6` + native gripper coordinate `1`, with existing closure override |

The adapter computes `correction = target - proposal`; adding this correction reconstructs the bounded target. The final learned component is therefore an **absolute action-target network with a residual adapter**. It is trained by supervised imitation, while the proposer policies remain frozen.

Model source: [action target](research/frozen_final/frozen_runner/target_model.py) · [target adapter](research/frozen_final/frozen_runner/action_target_adapter.py) · [CFM](research/frozen_final/frozen_runner/cfm_model.py).

## Results

**Frozen final evaluation:** two predeclared, genuinely new near-nominal initial states × six configurations = **12 rollouts**. Each rollout has 110 control steps at 20 Hz, with physics/force sampling at 200 Hz. These are two independent starts, not 12 independent starts.

| Configuration | Inserted | Strict zero-net-contact success² | Penetration rollouts³ | Peak hub net force ↓ | Late stall ↓ |
| :--- | :---: | :---: | :---: | ---: | :---: |
| PPO only | 0/2 | 0/2 | 1/2 | 547.94 N | 2/2 |
| **PPO + classical filter** | **2/2** | **2/2** | **0/2** | **0 N** | **0/2** |
| PPO + learned filter | 2/2 | 1/2 | 0/2 | 201.16 N | 0/2 |
| CFM only | 0/2 | 0/2 | 0/2 | 85.02 N | 1/2 |
| **CFM + classical filter** | **2/2** | **2/2** | **0/2** | **0 N** | **0/2** |
| CFM + learned filter | 2/2 | 1/2 | 0/2 | 276.83 N | 0/2 |

**Main finding.** Classical filtering completed all four proposer/start combinations with zero recorded wheel/hub and wheel/leg net contact force. Learned filtering also completed all four, but contact remained in two. The final evaluation does **not** establish an advantage for the learned variant over the classical filter.

² Strict success requires native insertion, retained grip with no recorded grasp loss, complete known sampled geometry, no above-tolerance overlap, no late stall, and zero recorded wheel/hub and wheel/leg net contact force. All final runs had zero unknown geometry states.

³ A penetration rollout has at least one sampled CAD overlap greater than `0.001 mm³`. All filtered runs remained below that tolerance at the sampled states. Peak force is the maximum across both runs for each configuration.

### Learned-component ablation

The final **classical versus learned** comparison switches the learned target **OFF versus ON**, while holding calibration, the observation input interface, checks, ADVANCE arbitration and the control budget fixed. Actual closed-loop observations may differ after the controllers execute different actions. This comparison isolates the contribution of learned candidates under the shared filter logic.

| Supervised component | TRAIN-mean baseline | Ridge baseline | Neural model | Metric |
| :--- | ---: | ---: | ---: | :--- |
| Action-target network | 0.011127 | 0.002073 | **0.001275** | Development arm-action MSE ↓ |
| CFM proposer | 0.011127 | 0.008933 | **0.001790** | Development arm-action MSE ↓ |

Imitation uses 300 successful-teacher rows from three TRAIN families and 200 development rows from two separate families. Failed training trajectories are retained for calibration, uncertainty analysis and diagnostics; they are not relabeled as successful imitation targets. Offline prediction improvement is reported separately from closed-loop insertion and contact outcomes.

### Measurement scope

- **Insertion:** the existing native predicate requires a final worst-hole absolute axial error of at most 8 mm and no native penetrating heuristic. It does not mean zero-gap seating.
- **Stalling:** final task failure together with less than 1 mm of axial progress over controls 91–110.
- **Geometry:** sampled CAD overlap is an independent measurement from simulator contact. Zero sampled overlap does not imply zero contact force.
- **Force:** pair-net simulator force is a measured proxy. No hardware damage threshold, continuous-time certificate or population-wide robustness claim is established by these two starts.

## Getting started

### Reference environment

The evaluated environment used Linux, Python 3.11, PyTorch `2.7.1+cu128`, ManiSkill `3.0.0b22` and SAPIEN `3.0.3`. Install a compatible GPU-enabled [PyTorch](https://pytorch.org/get-started/locally/) and [ManiSkill](https://github.com/haosulab/ManiSkill) environment before installing this project. ROS 2/RViz is used for visualization and saved-state replay.

```bash
git clone https://github.com/aryawuyitong/kinova_wheel_project.git
cd kinova_wheel_project

# Run inside your compatible simulation Python environment.
python -m pip install -e .
```

**This is a source release.** Trained weights, datasets, fitted calibration/normalization files, raw experiment records, reports and videos are not distributed here. The README includes selected presentation images. Full numerical reproduction additionally requires the matching external artifacts; archived launchers intentionally verify those original inputs and their hashes.

### Verify the current checkout

```bash
python -B tools/verify_repository.py
```

`code_manifest.json` records the current tracked file paths and SHA256 hashes.
The verifier checks complete tracked-file coverage and Python syntax without
loading a model or starting a simulation. Both hosting platforms publish the
same file tree, even though their earlier commit histories may differ.

### Inspect the original source snapshot

The original code-only release is commit [`332d310`](https://github.com/aryawuyitong/kinova_wheel_project/commit/332d310365f662cb6268c25708eb2d6c6ede1176). Its exact file manifest predates the current documentation and source-directory consolidation. To verify that immutable snapshot from a clone:

```bash
KINOVA_SOURCE_SNAPSHOT=$(mktemp -d)
git archive 332d310365f662cb6268c25708eb2d6c6ede1176 \
  | tar -x -C "$KINOVA_SOURCE_SNAPSHOT"
python -B "$KINOVA_SOURCE_SNAPSHOT/tools/verify_code_release.py" \
  --release-dir "$KINOVA_SOURCE_SNAPSHOT"
```

The verifier checks file hashes, original file coverage and Python syntax without importing the project or running a simulation. Run it on that original snapshot: later documentation additions are deliberately outside its exact-coverage manifest. See the [original source-release notes](https://github.com/aryawuyitong/kinova_wheel_project/blob/332d310365f662cb6268c25708eb2d6c6ede1176/README_CODE_RELEASE.md) for external-artifact requirements.

## Repository map

```text
kinova_wheel/                  Simulation environments, robot integration, CAD assets
scripts/                       PPO training and diagnostic utilities
tests/                         Project tests; some require external historical fixtures
runs/diagnostics/               Nominal helper source modules, without rollout data
research/
  frozen_final/sources/        Final controller and evaluation entrypoints
  frozen_final/frozen_runner/  Runtime filters, policy adapters and measurement code
  cfm_training/               CFM model, training, export and tests
  development_repair/         Development repair experiments and tests
  reference_helpers/          Shared collection and diagnostic helpers
  provenance/                 Distinct historical method specifications
tools/
  verify_repository.py        Current source-integrity verification
  legacy_publication/         Original publication utilities, retained for provenance
docs/assets/                   README diagrams and selected simulation images
code_manifest.json             Current organized source hashes
```

### Start reading here

| Topic | Source |
| :--- | :--- |
| Final candidate arbitration | [`classical_first_advance.py`](research/frozen_final/sources/classical_first_advance.py) |
| Finite nominal geometry checks | [`geometry_screen.py`](research/frozen_final/frozen_runner/geometry_screen.py) |
| Runtime observation and filtering contract | [`runtime_filter.py`](research/frozen_final/frozen_runner/runtime_filter.py) |
| Learned action-target model and training | [`target_model.py`](research/frozen_final/frozen_runner/target_model.py), [`train_action_target.py`](research/frozen_final/frozen_runner/train_action_target.py) |
| CFM model | [`cfm_model.py`](research/frozen_final/frozen_runner/cfm_model.py) |
| Frozen evaluation design | [`README_EN.txt`](research/frozen_final/sources/README_EN.txt) |

The research directories retain every distinct Python/shell implementation from
the evaluated source archive while removing repeated nested copies. See
[the research code guide](research/README.md) for the directory roles and the
external-artifact requirements of historical launchers.

## Research context

- Schulman et al. **Proximal Policy Optimization Algorithms.** [arXiv, 2017](https://arxiv.org/abs/1707.06347).
- Lipman et al. **Flow Matching for Generative Modeling.** [ICLR, 2023](https://openreview.net/forum?id=PqvMRDCJT9t).
- Hsu, Hu and Fisac. **The Safety Filter: A Unified View of Safety-Critical Control in Autonomous Systems.** [Annual Reviews, 2024](https://doi.org/10.1146/annurev-control-071723-102940).
- Wabersich and Zeilinger. **A predictive safety filter for learning-based control of constrained nonlinear dynamical systems.** [Automatica, 2021](https://doi.org/10.1016/j.automatica.2021.109597).

These works inform the policy and safety-filter framing. The implemented finite nominal screen is not presented as a formal CBF or a certified predictive safety filter.

## Author and license

**Yitong Wu** · Carnegie Mellon University · 11-785 Introduce to Deep Learning project  
Mentorship: **Nayesha Gandotra** , **Devansh Royal Jonnalagadda**.

Project code is available under [Apache License 2.0](LICENSE). Robot meshes and other included assets retain the notices in [LICENSE-3RD-PARTY](LICENSE-3RD-PARTY).
