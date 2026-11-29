"""Kinova Gen3 7-DoF arm with a Robotiq 2F-85 gripper, table-mounted.

docs/8-integrate-kinova-gen3-robotiq-2f85-into-maniskill.md. The asset is the
official ros_kortex description expanded once (see the asset's
asset_provenance.md); this agent is the ManiSkill-official ``xarm6_robotiq``
adapted to it. Nothing here is copied from the ridgeback_* packages.

What is specific to this robot, as opposed to the xarm6 base:

* seven arm joints ``joint_1..joint_7``; 1/3/5/7 are ``continuous`` in the URDF
  (SAPIEN loads them with +-inf limits), so every position controller that
  normalises its action space gets explicit bounds;
* per-joint ``force_limit`` from the official URDF effort (39 N.m on the first
  four joints, 9 N.m on the wrist) -- ManiSkill ignores the URDF field, so it
  is restated here;
* the 2F-85 drive joint keeps Kinova's name ``finger_joint`` (the kortex driver
  reports it under that name); the mirrored ``right_outer_knuckle_joint`` mimics it;
* the end-effector link is ``tcp``, a fixed frame 0.142 m out from the gripper
  base along the fingers: the finger-pad centre at the 40 mm grasp width the
  doc-5 wheel is held at (measured in SAPIEN: 0.130 m open, 0.144 m closed;
  xarm6_robotiq uses 0.15). Kinova's own ``tool_frame`` (0.12 m) is kept in the
  URDF but is not the control frame.

Gripper action convention: the ``finger_joint`` target in radians, 0 = open,
0.8 = closed. That is the opposite sign to Panda's normalised gripper column
(-1 = closed), so environments that hard-code the Panda value must map it per
robot.
"""
from copy import deepcopy

import numpy as np
import sapien.core as sapien
import torch

from dataclasses import dataclass

from pathlib import Path
from mani_skill.agents.base_agent import BaseAgent, Keyframe
from mani_skill.agents.controllers import *
from mani_skill.agents.controllers.pd_ee_pose import (
    PDEEPoseController,
    PDEEPoseControllerConfig,
)
from mani_skill.agents.registration import register_agent
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.geometry import rotation_conversions as rc
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.types import Array

ASSET_ROOT = Path(__file__).resolve().parents[2] / "assets"
# Official joint limits (kortex_description/arms/gen3/7dof/urdf/gen3_macro.xacro).
# Position limits are also in the URDF and therefore in SAPIEN; effort is not
# read by ManiSkill and is restated here as the PD force limit.
GEN3_JOINT_LOWER = np.array([-2 * np.pi, -2.24, -2 * np.pi, -2.57, -2 * np.pi, -2.09, -2 * np.pi])
GEN3_JOINT_UPPER = -GEN3_JOINT_LOWER
GEN3_EFFORT = [39.0, 39.0, 39.0, 39.0, 9.0, 9.0, 9.0]

# Official SRDF group states (kortex_move_it_config/.../7dof/gen3_robotiq_2f_85.srdf.xacro)
GEN3_HOME = [0.0, 0.26, 3.14, -2.27, 0.0, 0.96, 1.57]
GEN3_RETRACT = [0.0, -0.35, 3.14, -2.54, 0.0, -0.87, 1.57]
GRIPPER_OPEN = [0.0] * 6

# Deployment speed limit the simulation is constrained to (docs/8, "speed
# envelope"): Kinova's default MoveIt joint limit, the value the kortex
# stack runs with unless `use_hard_limits` is set.
GEN3_DEFAULT_JOINT_RATE = 0.41  # rad/s


class RateLimitedPDEEPoseController(PDEEPoseController):
    """PDEEPoseController whose per-step joint target is scaled down so that
    no joint is asked to move faster than ``config.max_joint_rate``, with the
    direction of the step preserved.

    A bound on the end-effector step cannot do this: the joint step for a
    given EE step depends on the Jacobian, and near the wrist's singular
    directions a 7 mm EE step asked for >1 rad/s on joint_6 (results/8, A6).
    Clamping after IK is what the real servo would do anyway; doing it here
    makes the policy see the same truncation in training.
    """

    def reset(self):
        super().reset()
        # The held target starts at wherever the arm is after the env reset.
        self._hold_qpos = None

    def set_action(self, action: Array):
        super().set_action(action)
        max_rate = getattr(self.config, "max_joint_rate", None)
        if max_rate is None or self._target_qpos is None:
            return
        limit = max_rate / self._control_freq
        q0 = self.articulation.get_qpos()[:, self.active_joint_indices]
        delta = self._target_qpos - q0
        # Scale the whole step by one factor (the fastest joint's overshoot),
        # never clamp per joint: a per-joint clamp bends the end-effector
        # direction, which is what the policy is actually commanding.
        worst = delta.abs().max(dim=-1, keepdim=True).values
        scale = torch.clamp(limit / worst.clamp_min(1e-9), max=1.0)
        # Hold semantics (docs/5.1, 2026-08-23): the stock controller re-bases
        # its target on the CURRENT joint state every step, so the steady-state
        # PD error under the held wheel's weight ratchets -- a zero action
        # drifts ~8 mm/s. A real servo holds its last commanded position. So
        # the step is applied to the previously commanded target, which is
        # allowed to lead the actual joints by at most one rate-limited step
        # (anti-windup), not to the sagged current state.
        hold = getattr(self, "_hold_qpos", None)
        if hold is None or hold.shape != q0.shape:
            hold = q0.clone()
        lead = limit * float(getattr(self.config, "hold_lead_fraction", 1.0))
        hold = q0 + torch.clamp(hold - q0, -lead, lead)
        self._target_qpos = hold + delta * scale
        self._hold_qpos = self._target_qpos.clone()
        if self.config.interpolate:
            self._step_size = (self._target_qpos - self._start_qpos) / self._sim_steps
        else:
            self.set_drive_targets(self._target_qpos)


@dataclass
class RateLimitedPDEEPoseControllerConfig(PDEEPoseControllerConfig):
    max_joint_rate: float = GEN3_DEFAULT_JOINT_RATE
    #: how far (in rate-limited steps) the held target may lead the actual
    #: joints. Bounds the force the hold can exert against a contact:
    #: lead * limit * stiffness. 1.0 let the arm pry the seated wheel out of
    #: the fingers (doc 5.1 v3: 19/32 drops); 0.25 still jams and pries the
    #: wheel out (v4). 0 = the stock re-basing controller, compliant in
    #: contact; gravity on the payload is compensated by the agent instead
    #: (payload_mass), which is what the real controller does.
    hold_lead_fraction: float = 0.0
    controller_cls = RateLimitedPDEEPoseController


@register_agent()
class KinovaGen3Robotiq2F85(BaseAgent):
    uid = "kinova_wheel_gen3_robotiq_2f85"
    # doc 5.1 v12d: the _msfixed variant applies the two deviations of
    # haosulab/ManiSkill-Robotiq_2F v0.1.0 from the kortex 2F-85 (inner-finger
    # limits [-0.8757, 0] -- the real four-bar can only fold one way -- and no
    # explicit inertials on the gram-scale finger links, whose ill-conditioned
    # mass ratios fed the closed-chain solver noise). Held-wheel zero-action
    # tilt drift 5 s: 12.7 -> 11.1 deg, in-grasp slip 5.8 -> 2.9 deg
    # (results/5.1 RUNBOOK 17:05). Kinematics identical to the kortex URDF.
    urdf_path = f"{ASSET_ROOT}/robots/kinova_gen3_robotiq_2f85/kinova_gen3_robotiq_2f85.urdf"
    # v12f: back on the kortex URDF. The _msfixed variant halved the in-grasp
    # slip but hit a PhysX GPU contact-pair explosion twice (v12d/v12d2 @1.353 M
    # deterministic replay; v12d3 @2.66 M on seed 1789) while no kortex run ever
    # did (v11 1.76 M, v12b 2.2 M). Suspect: the deleted finger inertials.

    urdf_config = dict(
        _materials=dict(
            gripper=dict(static_friction=2.0, dynamic_friction=2.0, restitution=0.0)
        ),
        link=dict(
            left_inner_finger_pad=dict(
                material="gripper", patch_radius=0.1, min_patch_radius=0.1
            ),
            right_inner_finger_pad=dict(
                material="gripper", patch_radius=0.1, min_patch_radius=0.1
            ),
        ),
    )

    keyframes = dict(
        rest=Keyframe(
            qpos=np.array(GEN3_HOME + GRIPPER_OPEN),
            pose=sapien.Pose([0, 0, 0]),
        ),
        retract=Keyframe(
            qpos=np.array(GEN3_RETRACT + GRIPPER_OPEN),
            pose=sapien.Pose([0, 0, 0]),
        ),
        zeros=Keyframe(
            qpos=np.zeros(13),
            pose=sapien.Pose([0, 0, 0]),
        ),
    )

    arm_joint_names = [
        "joint_1",
        "joint_2",
        "joint_3",
        "joint_4",
        "joint_5",
        "joint_6",
        "joint_7",
    ]

    # PD gains: xarm6_robotiq's 1e4 / 1e3 (doc 5.1 v12). v2-v11 used Panda's
    # 1e3 / 1e2; with the 2F-85 closed-chain squeeze the soft wrist (joint_6,
    # 9 N.m) was wound 0.23 rad / 5 s by the drives' unbalanced torque
    # (results/5.1 RUNBOOK, 14:10-15:05) -- a PhysX artifact also reported in
    # IsaacLab #3385 and confirmed for SAPIEN by the ManiSkill maintainer.
    # The force limit is the official effort, per joint.
    arm_stiffness = 1e4
    arm_damping = 1e3
    arm_friction = 0.1
    arm_force_limit = GEN3_EFFORT

    # Gripper. xarm6_robotiq uses force_limit=0.1 N.m (~2.5 N at the pads).
    # Measured (results/8): 4 N.m -> 70 N at the pads, 10 N.m -> 170 N (inside
    # the real 2F-85's 20-235 N). doc 5.1 v2-v11 used 10 N.m; the wrist wind-up
    # above is proportional to this torque (10 -> 0.5 N.m: 0.233 -> 0.016 rad),
    # v12b uses 5 N.m (~85 N at the pads): the wheel's in-grasp slip under
    # zero action is non-monotonic in the torque (2 N.m: 14.5 deg / 5 s, gravity
    # dominated; 10 N.m: 7.4 deg, chain asymmetry; 5 N.m: 5.8 deg, the minimum),
    # and with the stiff arm the total tilt drift is 12.7 deg / 5 s (v2: 20.5,
    # Panda: 0.7). Measured in results/5.1 RUNBOOK (15:05-15:15).
    gripper_stiffness = 1e5
    gripper_damping = 2000
    gripper_force_limit = 5.0
    gripper_friction = 1
    ee_link_name = "tcp"
    #: per-step EE delta bound (m and rad) for the pd_ee_delta_* controllers
    ee_step_bound = 0.1
    #: joint-space speed limit applied after IK in pd_ee_delta_pose (rad/s)
    max_joint_rate = GEN3_DEFAULT_JOINT_RATE
    #: mass (kg) of whatever the gripper holds, compensated at every sim step
    #: the way the real Gen3 compensates a configured payload: tau = J^T (m g)
    #: at the tcp. ManiSkill disables gravity on the robot's own links; the
    #: held object's weight would otherwise sag the arm ~8 mm/s under the
    #: re-basing controller (doc 5.1). Set by the env (the wheel's mass).
    payload_mass: float = 0.0
    #: payload centre of mass in the tcp frame (m); None = at the tcp
    payload_offset = None
    #: fraction of m*g actually applied. Tuned on the held wheel at 2 N.m
    #: gripper torque (doc 5.1): 1.0 over-compensates (+17 mm/5 s rise),
    #: 0.8 leaves 9 mm / 5 s of drift, mostly the gripper's own residual.
    payload_comp_gain: float = 0.0   # v2 config: no compensation (the policy compensates)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @property
    def _controller_configs(self):
        # -------------------------------------------------------------------------- #
        # Arm
        # -------------------------------------------------------------------------- #
        arm_pd_joint_pos = PDJointPosControllerConfig(
            self.arm_joint_names,
            lower=GEN3_JOINT_LOWER,
            upper=GEN3_JOINT_UPPER,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            friction=self.arm_friction,
            force_limit=self.arm_force_limit,
            normalize_action=False,
        )
        arm_pd_joint_delta_pos = PDJointPosControllerConfig(
            self.arm_joint_names,
            lower=-0.1,
            upper=0.1,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            friction=self.arm_friction,
            use_delta=True,
        )
        arm_pd_joint_target_delta_pos = deepcopy(arm_pd_joint_delta_pos)
        arm_pd_joint_target_delta_pos.use_target = True

        # PD ee position / pose. The speed envelope (docs/8) is enforced in
        # joint space by RateLimitedPDEEPoseController (max_joint_rate,
        # default 0.41 rad/s), not by the EE step bound: the same EE step maps
        # to very different joint steps across the workspace. The EE bound
        # stays at Panda's +-0.1 so the policy's action semantics are the
        # doc-5 ones; the env's _action_scale multiplies on top.
        arm_pd_ee_delta_pos = PDEEPosControllerConfig(
            joint_names=self.arm_joint_names,
            pos_lower=-self.ee_step_bound,
            pos_upper=self.ee_step_bound,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            friction=self.arm_friction,
            ee_link=self.ee_link_name,
            urdf_path=self.urdf_path,
        )
        arm_pd_ee_delta_pose = RateLimitedPDEEPoseControllerConfig(
            joint_names=self.arm_joint_names,
            pos_lower=-self.ee_step_bound,
            pos_upper=self.ee_step_bound,
            rot_lower=-self.ee_step_bound,
            rot_upper=self.ee_step_bound,
            max_joint_rate=self.max_joint_rate,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            friction=self.arm_friction,
            ee_link=self.ee_link_name,
            urdf_path=self.urdf_path,
        )
        arm_pd_ee_pose = PDEEPoseControllerConfig(
            joint_names=self.arm_joint_names,
            pos_lower=-2.0,
            pos_upper=2.0,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            friction=self.arm_friction,
            ee_link=self.ee_link_name,
            urdf_path=self.urdf_path,
            use_delta=False,
            normalize_action=False,
        )
        arm_pd_ee_target_delta_pos = deepcopy(arm_pd_ee_delta_pos)
        arm_pd_ee_target_delta_pos.use_target = True
        arm_pd_ee_target_delta_pose = deepcopy(arm_pd_ee_delta_pose)
        arm_pd_ee_target_delta_pose.use_target = True

        arm_pd_joint_vel = PDJointVelControllerConfig(
            self.arm_joint_names,
            -1.0,
            1.0,
            self.arm_damping,
            self.arm_force_limit,
            self.arm_friction,
        )
        arm_pd_joint_pos_vel = PDJointPosVelControllerConfig(
            self.arm_joint_names,
            GEN3_JOINT_LOWER,
            GEN3_JOINT_UPPER,
            self.arm_stiffness,
            self.arm_damping,
            self.arm_force_limit,
            self.arm_friction,
            normalize_action=False,
        )
        arm_pd_joint_delta_pos_vel = PDJointPosVelControllerConfig(
            self.arm_joint_names,
            -0.1,
            0.1,
            self.arm_stiffness,
            self.arm_damping,
            self.arm_force_limit,
            friction=self.arm_friction,
            use_delta=True,
        )

        # -------------------------------------------------------------------------- #
        # Gripper (Robotiq 2F-85, six-joint closed chain; see xarm6_robotiq)
        # -------------------------------------------------------------------------- #
        passive_finger_joint_names = [
            "left_inner_knuckle_joint",
            "right_inner_knuckle_joint",
            "left_inner_finger_joint",
            "right_inner_finger_joint",
        ]
        passive_finger_joints = PassiveControllerConfig(
            joint_names=passive_finger_joint_names,
            damping=0,
            friction=0,
        )

        # Kinova names the left outer knuckle joint ``finger_joint``; it is the
        # driven one. The right outer knuckle mirrors it.
        finger_joint_names = ["finger_joint", "right_outer_knuckle_joint"]
        mimic_config = dict(
            right_outer_knuckle_joint=dict(joint="finger_joint", multiplier=1.0, offset=0.0),
        )
        finger_mimic_pd_joint_pos = PDJointPosMimicControllerConfig(
            finger_joint_names,
            lower=None,
            upper=None,
            stiffness=self.gripper_stiffness,
            damping=self.gripper_damping,
            force_limit=self.gripper_force_limit,
            friction=self.gripper_friction,
            normalize_action=False,
            mimic=mimic_config,
        )
        finger_mimic_pd_joint_delta_pos = PDJointPosMimicControllerConfig(
            joint_names=finger_joint_names,
            lower=-0.15,
            upper=0.15,
            stiffness=self.gripper_stiffness,
            damping=self.gripper_damping,
            force_limit=self.gripper_force_limit,
            friction=self.gripper_friction,
            normalize_action=True,
            use_delta=True,
            mimic=mimic_config,
        )

        controller_configs = dict(
            pd_joint_delta_pos=dict(
                arm=arm_pd_joint_delta_pos,
                gripper_active=finger_mimic_pd_joint_delta_pos,
                gripper_passive=passive_finger_joints,
            ),
            pd_joint_pos=dict(
                arm=arm_pd_joint_pos,
                gripper_active=finger_mimic_pd_joint_pos,
                gripper_passive=passive_finger_joints,
            ),
            pd_ee_delta_pos=dict(
                arm=arm_pd_ee_delta_pos,
                gripper_active=finger_mimic_pd_joint_delta_pos,
                gripper_passive=passive_finger_joints,
            ),
            pd_ee_delta_pose=dict(
                arm=arm_pd_ee_delta_pose,
                gripper_active=finger_mimic_pd_joint_pos,
                gripper_passive=passive_finger_joints,
            ),
            pd_ee_pose=dict(
                arm=arm_pd_ee_pose,
                gripper_active=finger_mimic_pd_joint_pos,
                gripper_passive=passive_finger_joints,
            ),
            pd_joint_target_delta_pos=dict(
                arm=arm_pd_joint_target_delta_pos,
                gripper_active=finger_mimic_pd_joint_delta_pos,
                gripper_passive=passive_finger_joints,
            ),
            pd_ee_target_delta_pos=dict(
                arm=arm_pd_ee_target_delta_pos,
                gripper_active=finger_mimic_pd_joint_delta_pos,
                gripper_passive=passive_finger_joints,
            ),
            pd_ee_target_delta_pose=dict(
                arm=arm_pd_ee_target_delta_pose,
                gripper_active=finger_mimic_pd_joint_delta_pos,
                gripper_passive=passive_finger_joints,
            ),
            pd_joint_vel=dict(
                arm=arm_pd_joint_vel,
                gripper_active=finger_mimic_pd_joint_pos,
                gripper_passive=passive_finger_joints,
            ),
            pd_joint_pos_vel=dict(
                arm=arm_pd_joint_pos_vel,
                gripper_active=finger_mimic_pd_joint_pos,
                gripper_passive=passive_finger_joints,
            ),
            pd_joint_delta_pos_vel=dict(
                arm=arm_pd_joint_delta_pos_vel,
                gripper_active=finger_mimic_pd_joint_delta_pos,
                gripper_passive=passive_finger_joints,
            ),
        )
        return deepcopy_dict(controller_configs)

    def _after_loading_articulation(self):
        # Close the 2F-85 four-bar linkage with two drives (xarm6_robotiq). The
        # magic arrays come from
        # https://github.com/haosulab/cvpr-tutorial-2022/blob/master/debug/robotiq.py;
        # the joint origins in Kinova's 2F-85 macro are identical to the
        # ros-industrial ones they were computed for (checked in doc 8).
        outer_finger = self.robot.active_joints_map["right_inner_finger_joint"]
        inner_knuckle = self.robot.active_joints_map["right_inner_knuckle_joint"]
        pad = outer_finger.get_child_link()
        lif = inner_knuckle.get_child_link()

        p_f_right = [-1.6048949e-08, 3.7600022e-02, 4.3000020e-02]
        p_p_right = [1.3578170e-09, -1.7901104e-02, 6.5159947e-03]
        p_f_left = [-1.8080145e-08, 3.7600014e-02, 4.2999994e-02]
        p_p_left = [-1.4041154e-08, -1.7901093e-02, 6.5159872e-03]

        right_drive = self.scene.create_drive(
            lif, sapien.Pose(p_f_right), pad, sapien.Pose(p_p_right)
        )
        right_drive.set_limit_x(0, 0)
        right_drive.set_limit_y(0, 0)
        right_drive.set_limit_z(0, 0)

        outer_finger = self.robot.active_joints_map["left_inner_finger_joint"]
        inner_knuckle = self.robot.active_joints_map["left_inner_knuckle_joint"]
        pad = outer_finger.get_child_link()
        lif = inner_knuckle.get_child_link()

        left_drive = self.scene.create_drive(
            lif, sapien.Pose(p_f_left), pad, sapien.Pose(p_p_left)
        )
        left_drive.set_limit_x(0, 0)
        left_drive.set_limit_y(0, 0)
        left_drive.set_limit_z(0, 0)

        # Disable all collisions among the gripper links and the wrist link
        # they hang from (as xarm6_robotiq does, instead of many SRDF groups).
        gripper_links = [
            "right_inner_knuckle",
            "right_outer_knuckle",
            "left_inner_knuckle",
            "left_outer_knuckle",
            "right_inner_finger_pad",
            "left_inner_finger_pad",
            "right_outer_finger",
            "left_outer_finger",
            "robotiq_arg2f_base_link",
            "right_inner_finger",
            "left_inner_finger",
            "bracelet_link",
        ]
        for link_name in gripper_links:
            link = self.robot.links_map[link_name]
            link.set_collision_group_bit(group=2, bit_idx=31, bit=1)

    def before_simulation_step(self):
        super().before_simulation_step()
        m = float(self.payload_mass)
        if m <= 0.0 or not self.scene.gpu_sim_enabled:
            return
        arm = self.controller.controllers.get("arm") if hasattr(self.controller, "controllers") else None
        kin = getattr(arm, "kinematics", None)
        chain = getattr(kin, "pk_chain", None)
        if chain is None:
            return
        n = len(self.arm_joint_names)
        q = self.robot.get_qpos()[:, :n]
        # Weight acts at the payload's centre of mass, not at the tcp: the
        # wheel rides 70 mm out along the tool axis, and that lever alone
        # pitches the wrist (doc 5.1). payload_offset is the CoM in the tcp
        # frame, set by the env each reset.
        off = getattr(self, "payload_offset", None)
        loc = None
        if off is not None:
            loc = torch.as_tensor(off, dtype=torch.float32, device=chain.device)
            if loc.dim() == 1:
                loc = loc.expand(q.shape[0], 3)
        if loc is None:
            jac = chain.jacobian(q.to(chain.device))             # (N, 6, n), base frame
        else:
            from pytorch_kinematics import jacobian as pk_jac, transforms as pk_tf
            tool = pk_tf.Transform3d(pos=loc, device=chain.device)
            jac = pk_jac.calc_jacobian(chain, q.to(chain.device), tool=tool)
        root_q = self.robot.root.pose.q                         # base frame -> world
        g_world = torch.tensor([0.0, 0.0, -9.81 * m * float(self.payload_comp_gain)], device=self.device).expand(q.shape[0], 3)
        R = rc.quaternion_to_matrix(root_q)                     # (N, 3, 3)
        g_base = torch.bmm(R.transpose(1, 2), g_world.unsqueeze(-1)).squeeze(-1)
        # joint torque that cancels the payload's weight acting at the tcp
        tau = -torch.bmm(jac[:, :3, :].transpose(1, 2), g_base.unsqueeze(-1)).squeeze(-1)
        qf = torch.zeros((q.shape[0], self.robot.max_dof), device=self.device)
        qf[:, :n] = tau
        self.robot.qf = qf
        self.scene.px.gpu_apply_articulation_qf()

    def _after_init(self):
        self.finger1_link = sapien_utils.get_obj_by_name(
            self.robot.get_links(), "left_inner_finger_pad"
        )
        self.finger2_link = sapien_utils.get_obj_by_name(
            self.robot.get_links(), "right_inner_finger_pad"
        )
        self.tcp = sapien_utils.get_obj_by_name(
            self.robot.get_links(), self.ee_link_name
        )

    def is_grasping(self, object: Actor, min_force=0.5, max_angle=85):
        l_contact_forces = self.scene.get_pairwise_contact_forces(
            self.finger1_link, object
        )
        r_contact_forces = self.scene.get_pairwise_contact_forces(
            self.finger2_link, object
        )
        lforce = torch.linalg.norm(l_contact_forces, axis=1)
        rforce = torch.linalg.norm(r_contact_forces, axis=1)

        ldirection = self.finger1_link.pose.to_transformation_matrix()[..., :3, 1]
        rdirection = self.finger2_link.pose.to_transformation_matrix()[..., :3, 1]
        langle = common.compute_angle_between(ldirection, l_contact_forces)
        rangle = common.compute_angle_between(rdirection, r_contact_forces)
        lflag = torch.logical_and(
            lforce >= min_force, torch.rad2deg(langle) <= max_angle
        )
        rflag = torch.logical_and(
            rforce >= min_force, torch.rad2deg(rangle) <= max_angle
        )
        return torch.logical_and(lflag, rflag)

    @staticmethod
    def build_grasp_pose(approaching, closing, center):
        assert np.abs(1 - np.linalg.norm(approaching)) < 1e-3
        assert np.abs(1 - np.linalg.norm(closing)) < 1e-3
        assert np.abs(approaching @ closing) <= 1e-3
        ortho = np.cross(closing, approaching)
        T = np.eye(4)
        T[:3, :3] = np.stack([ortho, closing, approaching], axis=1)
        T[:3, 3] = center
        return sapien.Pose(T)

    def is_static(self, threshold: float = 0.2):
        qvel = self.robot.get_qvel()[..., :7]
        return torch.max(torch.abs(qvel), 1)[0] <= threshold

    @property
    def tcp_pos(self):
        return self.tcp.pose.p

    @property
    def tcp_pose(self):
        return self.tcp.pose


@register_agent()
class KinovaGen3Robotiq2F85Rigid(KinovaGen3Robotiq2F85):
    """doc 5.8.1.6: the same arm and gripper, but the six 2F-85 finger joints are
    locked (URDF limits collapsed to the 40 mm grasp closure, +-1e-4 rad). The
    drive-closed linkage let the held wheel settle 5 mm / 6 deg in the first
    second of every episode (tmp/doc581/drift_probe.log; Panda: 0.3 mm / 0.1 deg)
    -- an artifact of modelling the closed chain with springs, not something a
    real 2F-85 does with a 0.5 kg part. Joint count and order are unchanged, so
    every consumer of the 13-wide qpos (env specs, ROS export, rollout worker)
    works as is; the gripper controller pushes against hard limits instead of
    springs and the hand cannot open, which this task never needs."""
    uid = "kinova_wheel_gen3_robotiq_2f85_rigid"
    urdf_path = f"{ASSET_ROOT}/robots/kinova_gen3_robotiq_2f85/kinova_gen3_robotiq_2f85_rigid.urdf"


@register_agent()
class KinovaGen3Prismatic2F(KinovaGen3Robotiq2F85):
    """doc 5.8.1.6: same Gen3 arm, but the 2F-85 finger linkage is replaced by
    two prismatic pads driven like the Panda hand (PD, stiffness 4e4). The
    drive-closed six-bar model let the held wheel settle 5 mm / 6 deg in the
    first second of every episode (results/5.8.1, drift probe 2026-09-06: the
    four passive knuckle/finger joints deflect ~2 deg under the wheel's weight,
    which is more than the 1.75 mm interference the grasp relies on); locking
    those joints instead made the interference a rigid overlap and PhysX kicked
    the arm. Here the 1.5 mm interference per pad is taken up by the 4e4 N/m
    finger spring (~60 N per pad, like Panda's 70 N) and a 5 N wheel deflects it
    by 0.1 mm. Pad geometry, pad frames and the tcp (0.142 m) are those of the
    original model at the 40 mm grasp closure; the linkage meshes stay as
    fixed visuals. The hand can still open/close (q in [-0.024, 0.006]);
    q = 0 is the grasp closure, so the env's grasp/closed values are 0."""
    uid = "kinova_wheel_gen3_prismatic2f"
    urdf_path = f"{ASSET_ROOT}/robots/kinova_gen3_robotiq_2f85/kinova_gen3_prismatic2f.urdf"
    # doc 5.8.1.7: arm damping 1e3 capped the arm at ~3 mm / 0.43 deg per step
    # (~0.16 rad/s, the 0.41 rad/s joint-rate limiter never engaged) and made
    # a half-stick command move as much as a full one. With 1e2 the arm moves
    # 6-7 mm / 1.1 deg per step, the rate limiter is the binding bound (as on
    # the real position-servoed Gen3) and small commands are proportional;
    # zero-action drift is unchanged (results/5.8.1.6 rotation probes).
    arm_damping = 1e2
    keyframes = dict(
        rest=Keyframe(qpos=np.array(GEN3_HOME + [0.0, 0.0]), pose=sapien.Pose([0, 0, 0])),
        retract=Keyframe(qpos=np.array(GEN3_RETRACT + [0.0, 0.0]), pose=sapien.Pose([0, 0, 0])),
        zeros=Keyframe(qpos=np.zeros(9), pose=sapien.Pose([0, 0, 0])),
    )
    gripper_stiffness = 4e4
    gripper_damping = 1e2
    gripper_force_limit = 100.0

    @property
    def _controller_configs(self):
        cfgs = super()._controller_configs
        pad = PDJointPosMimicControllerConfig(
            ["left_finger_joint", "right_finger_joint"],
            lower=-0.024, upper=0.006,
            stiffness=self.gripper_stiffness, damping=self.gripper_damping, force_limit=self.gripper_force_limit,
            normalize_action=False,
            mimic=dict(right_finger_joint=dict(joint="left_finger_joint", multiplier=1.0, offset=0.0)),
        )
        out = {}
        for mode, d in cfgs.items():
            d = {k: v for k, v in d.items() if not k.startswith("gripper")}
            d["gripper"] = pad
            out[mode] = d
        return out

    def _after_loading_articulation(self):
        # no linkage to close; just keep the pads, the gripper base and the wrist from colliding with each other
        for link_name in ["left_inner_finger_pad", "right_inner_finger_pad", "robotiq_arg2f_base_link", "bracelet_link"]:
            self.robot.links_map[link_name].set_collision_group_bit(group=2, bit_idx=31, bit=1)
