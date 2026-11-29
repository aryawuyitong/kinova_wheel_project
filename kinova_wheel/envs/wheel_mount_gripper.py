"""One arm with a gripper: slide a grasped wheel onto the mount's five pegs.

The gripper variant of WheelMountSingleArm-v1. Three things change and each one
moves the difficulty somewhere else (docs/5-wheel-mount-with-gripper.md):

* The wheel is a separate body held in the fingers, not welded to the arm, so
  holding on becomes a way to fail. Its grip feature is a cuboid -- a cylinder
  cannot be held, measured: the fingers squeeze a smooth disc at ~600 N and
  squirt it out within two steps, and there is no form closure about the grip
  axis at all, so the wheel is free to turn in the hand and the clocking is what
  the assembly cares about.
* The holes are 20 mm across rather than 13, which puts the measured clearance
  at 4.28 mm instead of 0.78 -- five and a half times looser.
* The frame the policy is given is the true one. No perception bias, so no
  search behaviour is needed and nothing has to be inferred from history.

Observation and action are a matched pair: both live in the seated frame and
neither carries an absolute quantity, so the policy is a relative map that does
not care where in the workspace the mount happens to be. That is what lets a
planner place the arm anywhere and hand the last stretch to this skill.
"""
from mani_skill.agents.robots import PandaWristCam
from ..robots.kinova_gen3_robotiq_2f85 import KinovaGen3Robotiq2F85

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Union

import cv2
import dataclasses
import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat

from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.geometry import rotation_conversions as rc
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs import Pose
from mani_skill.utils.structs.types import GPUMemoryConfig, SceneConfig, SimConfig

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "custom" / "wheel_and_mount"
# ManiSkill's own tabletop floor texture (TableSceneBuilder references it).
# Dark wood plank floor, derived from the oak inside ManiSkill's own table.glb
# (tmp/doc7 recipe: extract baseColorTexture -> scale to the reference render's
# floor value -> six staggered planks with seams). ManiSkill ships no wood floor
# of its own; floor_tiles_06 is marble and reads nothing like the reference.
FLOOR_TEXTURE = ASSETS / "dark_wood_floor.png"
MM = 0.001

# IN THE MOUNT'S OWN FRAME. Unchanged from the welded-wheel task: same stand,
# same hub, same five 10 mm pegs on a 60 mm bolt circle.
HUB_IN_MOUNT = [0.077, 0.033, 0.125]
WHEEL_SEATED_IN_MOUNT_Q = [0.67249851, -0.67249851, 0.21850801, 0.21850801]
MOUNT_POSE = sapien.Pose(p=[0.083, -0.077, 0.0], q=euler2quat(0, 0, np.pi / 2))

# IN THE WHEEL'S OWN FRAME. Hole centres at mid-thickness: bolt circle radius
# 30 mm, first hole at 12 o'clock, then every 72 deg. Success and both reward
# stages are measured on these five points -- two points on the wheel axis would
# catch a tilt but not a rotation about the axis, and the assembly cares about
# that rotation.
HOLE_CENTERS_IN_WHEEL = [
    [0.030 * np.cos(np.radians(90 + i * 72)),
     0.030 * np.sin(np.radians(90 + i * 72)),
     0.015]
    for i in range(5)
]

# IN THE WHEEL'S OWN FRAME. Where the tool centre point sits when the wheel is
# held. The hand comes down from ABOVE and grips the block across its 40 mm
# faces, fingers closing horizontally -- the way a bar lying on a table gets
# picked up. The push onto the pegs is then along the wheel axis, which is
# PERPENDICULAR to the finger travel, so the load is carried by the face of the
# finger pads: form closure, not friction.
#
# The earlier grasp came in along the wheel axis with the palm behind the block,
# and pushed along the block's own length. Only friction resisted that, and it
# lost: under contact the block slid 30 mm along the finger pads into the palm
# and out the other side, so the "insertion" seen in training was the hand
# advancing while the wheel stood still. Every one of 32 evaluation episodes did
# it. That grasp had no form closure in the one direction that mattered.
#
# The wheel's seated frame is rolled 36 deg about its axis relative to vertical
# (that roll is what puts the holes on the pegs), so the block on the STL is
# rolled back by the same 36 deg to leave its 40 mm faces vertical in the world.
# The quaternion below is the top-down grasp expressed in the wheel frame; the
# tool sits at the block's midpoint along the axis, z = 60 mm.
# Position: the tool centre point IS the point between the finger pads -- the
# pads' collision boxes span z = -45 .. +9.5 mm in the tool frame, with the
# gripping surfaces around z = 0. So the tool goes at the block's midpoint,
# nothing added. (The finger LINK origins sit at z = -45, at the finger roots by
# the palm; offsetting the tool by that put the block against the palm with the
# fingertips 45 mm below it, closing on air. Measured, then read off the
# collision boxes rather than reasoned about.)
BLOCK_FRICTION = 2.0            # matches the Panda finger pads
WHEEL_CONTACT_OFFSET = 0.002    # m, see _load_scene
BLOCK_YAW = -np.radians(36.0)  # block's 40 mm axis follows the finger travel of GRASP_IN_WHEEL
GRASP_IN_WHEEL = sapien.Pose(p=[0, 0, 0.070], q=[0.32102, -0.630037, -0.32102, -0.630037])
GRIP_HALF_WIDTH = 0.020          # the cuboid is 40 mm across the fingers
FINGER_SQUEEZE = 0.00175         # fingers commanded inside the surface, for grip force


# ------------------------------------------------------------- robot table
# Everything in this env that depends on which arm holds the wheel (doc 8).
# The task -- objects, grasp geometry, reward, success -- is robot-agnostic;
# only these few numbers change. The Panda row is the doc-5 setup verbatim.
@dataclass(frozen=True)
class RobotSpec:
    base_pose: sapien.Pose
    #: full-qpos IK seed for the doc-5 start pose (arm joints; gripper joints
    #: are overwritten by ``grasp_gripper_qpos``)
    ik_seed_arm_qpos: List[float]
    #: gripper part of the recorded IK seed (exported to MoveIt as-is)
    ik_seed_gripper_qpos: List[float]
    #: gripper joint values that hold the 40 mm block with FINGER_SQUEEZE
    grasp_gripper_qpos: List[float]
    #: value written into the policy's gripper column every step (keeps the
    #: hand shut; the controller's own units, see each agent)
    closed_gripper_action: float
    #: s_home arm joints for the Global variant (doc 7.1)
    home_arm_qpos: List[float]
    #: tool frame in the wheel frame at the grasp
    grasp_in_wheel: sapien.Pose


# Panda: tool frame z = approach, y = finger travel, pads centred at z = 0.
_PANDA_SPEC = RobotSpec(
    base_pose=sapien.Pose([-0.615, 0, 0]),
    # Found by searching seeds offline (tmp/seed_search_v5.py); from it the IK
    # lands within 0.04 mm. The solver has no notion of joint limits and will
    # happily return a configuration past them, so the seed has to start in a
    # basin that reaches the wanted pose from inside them.
    ik_seed_arm_qpos=[-0.4909, 0.225, 0.4711, -2.4146, -0.2001, 2.607, -2.2134],
    ik_seed_gripper_qpos=[0.0182, 0.0182],
    grasp_gripper_qpos=[GRIP_HALF_WIDTH - FINGER_SQUEEZE] * 2,
    closed_gripper_action=-1.0,
    # s_home is NOT the env's to choose: it is the pose doc-7 preprocessing
    # runs from, the `lifted` group state in
    # maniskill_panda_moveit_config/config/panda.srdf (home_pose:=lifted).
    # The doc-7.1 smoke test asserts the two stay equal joint for joint.
    home_arm_qpos=[-0.7941, -0.5039, 0.569, -1.9033, 0.2645, 1.472, -2.6131],
    grasp_in_wheel=GRASP_IN_WHEEL,
)

# Kinova Gen3 7-DoF + Robotiq 2F-85 (doc 8). The agent's `tcp` uses the same
# axis convention as Panda's (z out of the fingers, y = finger travel, origin
# at the pad centre at the 40 mm grasp width), so the grasp pose carries over.
# The 2F-85 is a six-joint closed chain driven by `finger_joint`; the qpos
# order is [finger, l_inner_knuckle, r_outer_knuckle, r_inner_knuckle,
# l_inner_finger, r_inner_finger] with multipliers [1, 1, 1, 1, -1, -1].
# 0.4875 rad is the closure at which the pads are 40 - 2*1.75 mm apart
# (measured sweep, results/8: 0.45 -> 40.7 mm, 0.50 -> 35.1 mm).
_GEN3_GRIP = 0.4875
_GEN3_SPEC = RobotSpec(
    base_pose=sapien.Pose([-0.615, 0, 0]),
    # Found by tmp/doc8/find_ik_seed.py (results/8): of 47 in-limit IK
    # solutions for the nominal start this one keeps the home topology
    # (joint_3 near pi, joint_4 negative: elbow up) with the largest margin
    # to the limits, 0.93 rad.
    ik_seed_arm_qpos=[0.5356, 0.8139, 2.2129, -1.6172, 0.7185, -1.0852, -2.1663],
    ik_seed_gripper_qpos=[_GEN3_GRIP] * 4 + [-_GEN3_GRIP] * 2,
    grasp_gripper_qpos=[_GEN3_GRIP] * 4 + [-_GEN3_GRIP] * 2,
    closed_gripper_action=0.8,   # finger_joint target, rad; force-limited squeeze
    # s_home (doc 9): same conditions as Panda's `lifted` -- wheel facing the
    # mount (tcp orientation = s_init's), carried high -- solved by the env's
    # IK from the s_init seed. Panda's own carry point (0.42, 0, 0.55) is out
    # of the Gen3's reach with the tool vertical; (0.35, 0, 0.45) in base_link
    # is the highest point with >= 0.3 rad to every joint limit (results/9).
    # Must match the `lifted` group state of the Gen3 MoveIt config.
    home_arm_qpos=[0.931, 0.2818, 1.8451, -1.2692, 0.2776, -1.7858, -1.8657],
    grasp_in_wheel=GRASP_IN_WHEEL,
)

# doc 5.8.1.6: prismatic-pad variant -- same arm seeds/home, two finger joints whose 0 is the 40 mm grasp closure
_GEN3P_SPEC = dataclasses.replace(_GEN3_SPEC, ik_seed_gripper_qpos=[0.0, 0.0], grasp_gripper_qpos=[0.0, 0.0], closed_gripper_action=0.0)

ROBOT_SPECS: Dict[str, RobotSpec] = {
    "panda_wristcam": _PANDA_SPEC,
    "kinova_wheel_gen3_robotiq_2f85": _GEN3_SPEC,
    "kinova_wheel_gen3_robotiq_2f85_rigid": _GEN3_SPEC,   # doc 5.8.1.6: locked-finger variant, same frames
    "kinova_wheel_gen3_prismatic2f": _GEN3P_SPEC,
}

PEG_LENGTH = 0.040


@register_env("KinovaWheelMountGripper-v1", max_episode_steps=100)
class WheelMountGripperEnv(BaseEnv):
    SUPPORTED_ROBOTS = list(ROBOT_SPECS)
    SUPPORTED_REWARD_MODES = ["dense", "none"]
    agent: Union[PandaWristCam, KinovaGen3Robotiq2F85]

    _ik_iterations = 20

    # Start distance is measured from the PEG TIPS to the wheel's mating face,
    # not from the seated pose. The pegs are 40 mm long, so the wheel actually
    # travels 110 mm to seat.
    _tip_clearance = 0.070
    _start_backoff = _tip_clearance + PEG_LENGTH

    # Mount randomization. The along-axis range is the one the short start
    # constrains: the mount moving d toward the wheel leaves 70 - d mm between
    # the peg tips and the wheel face, so d = 70 mm is where they touch. 30 mm
    # keeps 40 mm in hand.
    _mount_axial_range = 0.030
    _mount_lateral_range = 0.100
    _mount_yaw_range = np.deg2rad(15)
    _mount_clock_range = np.deg2rad(36)

    # Measured on this mesh (tmp/hole_play_v5.py): 4.28 mm of clearance in the
    # worst direction, and a seated wheel can sit 4.76 mm off centre with all
    # five pegs still in. A coupled 3D threshold therefore cannot go below
    # 4.76 mm without calling an assembled wheel a failure. 8 mm leaves
    # sqrt(8^2 - 4.76^2) = 6.4 mm of axial budget, which is 79% of the hole
    # engaged on a 30 mm disc.
    #
    # And a second, lateral limit at that same 4.76 mm, so the criterion cannot
    # be met by anything but an assembly. Past 4.76 mm of lateral offset the
    # five pegs cannot all be inside their holes -- geometry, not a choice -- so
    # any such state is rejected outright however close it is axially. Strict by
    # design: it may turn away a real assembly sitting right at the edge, and it
    # will never accept a non-assembly.
    _success_dist = 0.008
    _success_depth = 0.008           # m; worst-hole axial error (v9 criterion)
    _pen_axial = 0.025               # m; peg >= 15 mm inside the disc's axial extent ...
    _pen_lateral = 0.008             # m; ... yet >= 8 mm off its hole centre -> inside disc material
    _success_lateral = 0.00476       # m; no longer part of success (kept for the probes)
    _align_gate = 0.002
    _align_scale_coarse = 5.0
    _align_scale_fine = 50.0
    # Coarse scale 2, not 5, and the alignment term is paid in full once the
    # pegs are entering. Measured with the first version of this reward: the
    # policy lined up (3.8 mm lateral, inside clearance), then parked 5 mm short
    # of the peg tips and never moved again -- alignment was already paid in
    # full, the coarse insertion term was worth only 1.7 more from there to
    # seated, and touching the pegs risked disturbing the alignment it was being
    # paid for. Once a peg is in a hole the geometry holds the alignment, so the
    # alignment term is granted in full there rather than measured; scale 2 puts a slope on the last
    # 65 mm; and 20 for success widens the gap between going in and parking.
    _insert_scale_coarse = 2.0
    _insert_scale_fine = 50.0      # v10: on depth (m); 8 mm -> 1.55 of 2.5
    _align_until = PEG_LENGTH          # alignment paid only before the tips
    _near_field = 0.020
    _drop_penalty = 5.0
    _success_reward = 10.0         # v10: ceiling of the shaped reward, not a jump

    # 0.5, not the 0.1 the welded task ended on. What matters is the random step
    # the policy's own noise takes, measured against the clearance: at 0.5 that
    # is 25 mm against 4.28 mm of play, a ratio of 5.8, and the welded task
    # learned fine at 6.4. The approach costs about 8 steps of the 100.
    # 0.25: half of the 0.5 the noise-to-clearance argument allowed. The
    # tilt the fingers let the wheel take comes from sideways acceleration,
    # and a 50 mm commanded step at full scale is what produces it. At 0.25
    # the approach costs about 16 of the 100 steps and the noise-to-clearance
    # ratio is 2.9, still well inside what learns.
    _action_scale = 0.25
    # Rotation keeps the full 0.5. The controller delivers only ~35% of a
    # commanded rotation (measured: full stick, 10 steps, 4.4-5.8 deg of the
    # 14.3 commanded), so at 0.25 a full-stick turn is ~0.5 deg/step and the
    # +-15 deg mount yaw needs 30 steps of saturated action to take out --
    # v5/v5b never learned to: the wheel arrived at the pegs with its start
    # tilt intact (median 6.9 deg at step 10 and at step 100), wedged in the
    # hole play, and the deterministic policy sat at 4.7 mm lateral, right on
    # the 4.76 mm criterion. The grasp tolerates full-scale rotation
    # (tmp/grasp_motion_test_gpu.py: spin_about_axis 0.68 mm / 0.54 deg).
    _action_scale_rot = 0.5
    _tilt_limit = np.deg2rad(8.0)     # atan(clearance / disc thickness)
    _centred_scale = 0.005            # m; v7 soft alignment factor on the insertion terms

    def __init__(self, *args, robot_uids="kinova_wheel_gen3_robotiq_2f85", residual_history: int = None,
                 action_penalty: float = None, gripper_stiffness: float = None,
                 nullspace_gain: float = None, **kwargs):
        kwargs.setdefault("control_mode", "pd_ee_delta_pose")
        self.robot_spec: RobotSpec = ROBOT_SPECS[robot_uids]
        if residual_history is not None:
            self.residual_history = int(residual_history)
        if action_penalty is not None:
            self._action_penalty = float(action_penalty)
        if gripper_stiffness is not None:
            # doc 5.5: the finger PD's stiffness IS the clamping force here
            # (force = commanded interference x stiffness). At the doc-5 default
            # 1e3 the 1.75 mm squeeze clamps with only 1.75 N -- 1/50 of a real
            # Panda. 4e4 gives ~70 N, and measured (results/5.4 RUNBOOK) keeps
            # the wheel in hand 32/32 under a full-speed push into the mount
            # instead of 21/32. Force limit and pad friction were verified to
            # change nothing (the fingers are pushed open, they do not slip).
            from mani_skill.agents import REGISTERED_AGENTS
            REGISTERED_AGENTS[robot_uids].agent_cls.gripper_stiffness = float(gripper_stiffness)
        # doc 5.3 state (mechanism kept, default off -- see docs/5.3)
        self._cmd_seated = None
        self._prev_tcp_seated = None
        self._residual_step = -1
        super().__init__(*args, robot_uids=robot_uids, **kwargs)
        if nullspace_gain is not None:
            # doc 5.6: the arm's delta IK pushes joints toward mid-range in
            # the null space of J (see kinematics.compute_ik). The policy's
            # action and observation are untouched.
            arm = self.agent.controller.controllers["arm"]
            arm.config.delta_solver_config = dict(arm.config.delta_solver_config,
                                                  nullspace_limit_gain=float(nullspace_gain))

    @property
    def _arm_dof(self) -> int:
        return len(self.robot_spec.ik_seed_arm_qpos)

    @property
    def _ik_seed_qpos(self) -> List[float]:
        """Full-qpos IK seed (arm + gripper), the value the scene exporter
        records as ``ik_seed_qpos`` for the MoveIt side."""
        return list(self.robot_spec.ik_seed_arm_qpos) + list(self.robot_spec.ik_seed_gripper_qpos)

    @property
    def _default_sim_config(self):
        return SimConfig(
            # v11: 200 Hz / 30 position iterations. At 100 Hz / 15 the pegs
            # tunnel through the disc when the wheel is driven in at speed
            # (tmp/entry_pen_test.py: 28/32 at full stick, 15/32 at half; with
            # 200 Hz + more iterations 1/32 at half). Roughly 2x sim cost.
            sim_freq=200,
            scene_config=SceneConfig(solver_position_iterations=30),
            gpu_memory_config=GPUMemoryConfig(
                # v17: EXACT v11 values. The v15 "4x" attempt set
                # collision_stack_size = 8.4e9 which exceeds int32 and wraps
                # inside SAPIEN/PhysX (the v15 log then complains the stack is
                # smaller than 9 MB) -- it CAUSED crashes instead of preventing
                # them (v16: first-ever 30-iteration crash, 1.18 M). 2.1e9 sits
                # just under the int32 ceiling and is the proven-stable value.
                collision_stack_size=2_100_000_000,
                max_rigid_patch_count=2**22,
                max_rigid_contact_count=2**22,
                temp_buffer_capacity=2**27,
                heap_capacity=2**28,
            )
        )

    @property
    def _default_sensor_configs(self):
        return [CameraConfig(
            "base_camera",
            sapien_utils.look_at(eye=[0.4, 0.4, 0.5], target=[0.05, 0.0, 0.08]),
            128, 128, np.pi / 2, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        return CameraConfig(
            "render_camera",
            sapien_utils.look_at(eye=[0.55, 0.55, 0.45], target=[0.05, 0.0, 0.08]),
            512, 512, 1, 0.01, 100)

    def _load_agent(self, options: dict):
        super()._load_agent(options, self.robot_spec.base_pose)

    def _after_reconfigure(self, options: dict):
        super()._after_reconfigure(options)
        # Agents that compensate payload gravity (Gen3, doc 5.1) get the
        # held wheel's mass; the real controller is configured the same way.
        if hasattr(self.agent, "payload_mass") and hasattr(self, "wheel"):
            self.agent.payload_mass = float(self.wheel.mass[0])
            # wheel CoM (its frame origin) in the tcp frame, from the grasp pose
            inv = self.robot_spec.grasp_in_wheel.inv()
            self.agent.payload_offset = [float(v) for v in inv.p]

    # Table scale. The default 1.75 table spans ref x [-0.11, 1.10] -- too
    # small for the doc-7 task region (x up to ref 1.19 plus mount margin).
    # 2.4 puts the tabletop at ref x [-0.33, 1.32], y +-1.66; the top stays at
    # z = 0 by the builder's construction, so nothing about the task physics
    # changes inside the old footprint.
    _table_scale = 2.4

    # Scene palette. Purely cosmetic -- observations are state, never pixels,
    # so none of this touches training; it only makes the eval videos and the
    # RViz scene readable. The three moving parts get saturated, mutually
    # distant hues and the table a dark neutral so they read against it. The
    # same RGB values are emitted into the snapshot (export_peg_insertion_scene)
    # so an object looks the same in ManiSkill and in RViz.
    # Sampled off the reference render the user supplied (Downloads/image.png):
    # dark wood floor, warm oak table, and the tabletop props' red/blue. Values
    # here are LINEAR base colours; the target sRGB each one renders to is in
    # the trailing comment, and _measure_palette() in tmp/doc7 checks them.
    # The wheel and the mount are small, tilted, partly shadowed surfaces, so
    # the same base colour renders darker on them than on the broad flat table.
    # Measured that gap once and scaled these up to compensate (3.4x, 2.8x) --
    # do not "simplify" them back to the table's convention.
    COLOR_WHEEL = (0.061, 0.152, 0.491, 1.0)      # blue cup   -> ~(0.16, 0.24, 0.42)
    COLOR_MOUNT_HUB = (0.290, 0.020, 0.011, 1.0)  # red cup    -> ~(0.36, 0.11, 0.08)
    COLOR_MOUNT_LEG = (0.020, 0.018, 0.017, 1.0)  # the dark bin -> ~(0.14, 0.13, 0.13)

    @staticmethod
    def _material(rgba, *, metallic=0.0, roughness=0.6, specular=0.5):
        mat = sapien.render.RenderMaterial()
        mat.set_base_color(list(rgba))
        mat.metallic = metallic
        mat.roughness = roughness
        mat.specular = specular
        return mat

    def _paint_actor(self, actor, rgba, *, metallic=0.0, roughness=0.6):
        """Repaint an actor already built from a textured file.

        The table arrives as a GLB with its own wood texture, so there is no
        material to pass at build time -- the colour has to be pushed onto the
        render shapes afterwards, and the base-colour texture cleared or it
        would tint straight back over the new colour.
        """
        for obj in actor._objs:
            body = obj.find_component_by_type(sapien.render.RenderBodyComponent)
            if body is None:
                continue
            for shape in body.render_shapes:
                for part in getattr(shape, "parts", [shape]):
                    mat = part.material
                    mat.set_base_color_texture(None)
                    mat.set_base_color(list(rgba))
                    mat.metallic = metallic
                    mat.roughness = roughness

    def _texture_actor(self, actor, texture_path, *, roughness=1.0, metallic=0.0):
        """Put an image on an actor's base colour instead of a flat colour.

        There is deliberately no tint argument: SAPIEN ignores base_color
        entirely once base_color_texture is bound (measured -- a pure red
        base_color still renders the tile texture grey). Recolouring a
        textured surface means pre-processing the image file.
        """
        tex = sapien.render.RenderTexture2D(
            filename=str(texture_path), mipmap_levels=4)
        for obj in actor._objs:
            body = obj.find_component_by_type(sapien.render.RenderBodyComponent)
            if body is None:
                continue
            for shape in body.render_shapes:
                for part in getattr(shape, "parts", [shape]):
                    mat = part.material
                    mat.base_color_texture = tex
                    mat.metallic = metallic
                    mat.roughness = roughness

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(env=self)
        self.table_scene.build(scale=self._table_scale)
        # The table keeps table.glb's own oak texture -- painting it a flat
        # colour left only the normal map's relief, which renders as coarse
        # corduroy ridges instead of wood grain.
        # The floor keeps a texture rather than a flat colour -- a single colour
        # reads as a void. This is ManiSkill's own floor_tiles_06, the texture
        # TableSceneBuilder itself references (commented out) for tabletop
        # scenes; base_color tints it toward the reference render's darker
        # floor while the tile pattern stays.
        self._texture_actor(self.table_scene.ground, FLOOR_TEXTURE, roughness=1.0)

        # Two pieces, because clocking turns the hub about its own axis and a
        # stand turning with it would tip over -- the hub sits 125 mm up, so
        # even 10 deg would swing the foot 22 mm sideways.
        for name, mesh in (("wheel_mount_leg", "wheel_mount_leg.stl"),
                           ("wheel_mount_hub", "wheel_mount_hub.stl")):
            b = self.scene.create_actor_builder()
            b.add_nonconvex_collision_from_file(filename=str(ASSETS / mesh), scale=[MM] * 3)
            b.add_visual_from_file(
                filename=str(ASSETS / mesh), scale=[MM] * 3,
                material=self._material(
                    self.COLOR_MOUNT_LEG if "leg" in name else self.COLOR_MOUNT_HUB,
                    metallic=0.0,
                    roughness=0.95 if "leg" in name else 0.45))
            b.initial_pose = MOUNT_POSE
            setattr(self, name.replace("wheel_", ""), b.build_kinematic(name=name))
        self.mount = self.mount_hub

        # The wheel is a dynamic body now. The DISC's collision comes from the
        # committed convex decomposition -- a convex hull would seal the bolt
        # holes. The GRIP BLOCK is a primitive box on top of that, yawed so its
        # 40 mm faces meet the finger pads of GRASP_IN_WHEEL flat-on.
        b = self.scene.create_actor_builder()
        b.add_multiple_convex_collisions_from_file(
            filename=str(ASSETS / "wheel_disc.stl.coacd.ply"), scale=[MM] * 3)
        # the block alone gets the finger pads' friction (Panda gripper material
        # is 2.0; the scene default 0.3 averaged with it let the 0.5 kg disc,
        # hanging 70 mm out of the pinch, swing 20-30 deg in the hand under a
        # full-speed action -- measured in tmp/grasp_motion_test_gpu.py)
        b.add_box_collision(
            pose=sapien.Pose(p=[0, 0, 0.030 + 0.030], q=euler2quat(0, 0, BLOCK_YAW)),
            half_size=[0.020, 0.010, 0.030],
            material=sapien.physx.PhysxMaterial(static_friction=BLOCK_FRICTION, dynamic_friction=BLOCK_FRICTION, restitution=0.0))
        b.add_visual_from_file(
            filename=str(ASSETS / "wheel_gripper.stl"), scale=[MM] * 3,
            material=self._material(self.COLOR_WHEEL, metallic=0.1, roughness=0.5))
        b.initial_pose = sapien.Pose(p=[0, 0, 0.5])
        self.wheel = b.build(name="wheel")
        # The scene default contact_offset is 20 mm on every shape. The hand sits
        # ~8 mm above the disc, so on physx_cuda the 233 disc pieces flood the
        # hand/finger-vs-wheel pair with candidate contacts and the finger-block
        # contact is dropped: the fingers close 18 -> 0 mm through the block in
        # three steps (measured; CPU holds, and GPU holds the moment the disc is
        # removed or this offset is shrunk). 2 mm keeps the grasp; the mount keeps
        # 20 mm so the wheel-peg pair still sees 22 mm.
        for body in self.wheel._bodies:
            for shape in body.get_collision_shapes():
                shape.contact_offset = WHEEL_CONTACT_OFFSET

        self._hole_local = common.to_tensor(HOLE_CENTERS_IN_WHEEL, device=self.device)
        n = self.num_envs
        self._mount_nominal = Pose.create_from_pq(
            p=common.to_tensor(MOUNT_POSE.p, device=self.device).repeat(n, 1),
            q=common.to_tensor(MOUNT_POSE.q, device=self.device).repeat(n, 1))
        self._nominal_seated = self._mount_nominal * Pose.create_from_pq(
            p=common.to_tensor(HUB_IN_MOUNT, device=self.device).repeat(n, 1),
            q=common.to_tensor(WHEEL_SEATED_IN_MOUNT_Q, device=self.device).repeat(n, 1))
        # Seat frame inside the HUB ACTOR's own frame. seated_pose derives
        # from the hub pose through this every time it is read (the way the
        # peg task derives box_hole_pose from box.pose), so a state injection
        # -- reset_to_env_states skips _initialize_episode -- can never leave
        # a stale seat frame behind. Before this, seated_pose was cached at
        # reset and injection silently mis-scored reward and success.
        self._seat_in_hub_p = common.to_tensor(HUB_IN_MOUNT, device=self.device).repeat(n, 1)
        self._seat_in_hub_q = common.to_tensor(WHEEL_SEATED_IN_MOUNT_Q, device=self.device).repeat(n, 1)
        # remembers last step's grasp so a release can be spotted the step it
        # happens, which is when the penalty has to land
        self._was_grasped = torch.ones((n,), device=self.device)
        # doc 5.3: (num_envs, k, 6) rolling history of (commanded - actual) EE
        # motion in the seated frame, newest first, normalised by action scale.
        self._residual_hist = torch.zeros(
            (n, max(self.residual_history, 1), 6), device=self.device)

    @property
    def seated_pose(self) -> Pose:
        return self.mount_hub.pose * Pose.create_from_pq(
            p=self._seat_in_hub_p, q=self._seat_in_hub_q)

    @property
    def _seated_inv(self) -> Pose:
        return self.seated_pose.inv()

    def _quat_zyx(self, roll: torch.Tensor, pitch: torch.Tensor,
                  yaw: torch.Tensor) -> torch.Tensor:
        """Batched R = Rz(yaw) * Ry(pitch) * Rx(roll), the ZYX convention the
        B-CTMP integration's object_pose uses on both sides of the wire."""
        zero = torch.zeros_like(roll)
        qz = rc.axis_angle_to_quaternion(torch.stack([zero, zero, yaw], dim=1))
        qy = rc.axis_angle_to_quaternion(torch.stack([zero, pitch, zero], dim=1))
        qx = rc.axis_angle_to_quaternion(torch.stack([roll, zero, zero], dim=1))
        return rc.quaternion_multiply(rc.quaternion_multiply(qz, qy), qx)

    def _layout_from_mount_pose(self, mount_pose, env_idx: torch.Tensor):
        """Pin the layout to a given object pose instead of randomizing.

        ``mount_pose`` rows are [x, y, z, roll, pitch, yaw] of the protocol
        object frame: origin at the seat point, axes equal to the WORLD axes
        at the nominal layout. In that frame the training randomization is
        exactly (x, y, yaw, roll): shifts move the seat point, dyaw is yaw,
        and the hub's clocking is roll (the nominal seat axis lies along
        world x). The seat frame itself is object_pose composed with the
        constant nominal seat orientation.

        The wheel starts aligned with the GIVEN seat, backed off -- zero
        perturbation. This is what the snapshot export and the rollout
        worker's startup validation reset to; certification injects its own
        states and never calls this. The leg takes the pose with roll pinned
        back to zero: it does not turn with the hub's clocking.
        """
        values = common.to_tensor(mount_pose, device=self.device)
        if values.ndim == 1:
            values = values[None, :]
        if values.shape[0] == self.num_envs:
            values = values[env_idx]
        elif values.shape[0] != len(env_idx):
            raise ValueError(
                f"mount_pose must have batch size {len(env_idx)} or "
                f"{self.num_envs}, got {values.shape[0]}")
        if values.shape[1] != 6:
            raise ValueError(
                "mount_pose rows must be [x, y, z, roll, pitch, yaw]")
        p = values[:, :3]
        roll, pitch, yaw = values[:, 3], values[:, 4], values[:, 5]
        q_nom = self._nominal_seated.q[env_idx]
        seat_full = Pose.create_from_pq(
            p=p, q=rc.quaternion_multiply(self._quat_zyx(roll, pitch, yaw), q_nom))
        seat_planar = Pose.create_from_pq(
            p=p, q=rc.quaternion_multiply(
                self._quat_zyx(torch.zeros_like(roll), pitch, yaw), q_nom))
        seat_to_hub = Pose.create_from_pq(
            p=self._seat_in_hub_p[env_idx], q=self._seat_in_hub_q[env_idx]).inv()
        hub_pose = seat_full * seat_to_hub
        leg_pose = seat_planar * seat_to_hub
        axis = rc.quaternion_to_matrix(seat_full.q)[:, :, 2]
        wheel_start = Pose.create_from_pq(
            p=seat_full.p + axis * self._start_backoff, q=seat_full.q)
        return leg_pose, hub_pose, wheel_start

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self.agent.robot.set_pose(self.robot_spec.base_pose)

            mount_pose = options.get("mount_pose")
            if mount_pose is not None:
                # Pinned layout for snapshot export / worker startup: the
                # object pose is given, the wheel starts aligned with it.
                leg_pose, hub_pose, wheel_start = self._layout_from_mount_pose(
                    mount_pose, env_idx)
            else:
                # --- randomize the mount, about its own hub axis so the axis
                # stays put and only the peg direction turns
                hub0 = self._nominal_seated.p[env_idx]
                shift = torch.zeros((b, 3))
                shift[:, 0] = (torch.rand(b) * 2 - 1) * self._mount_axial_range
                shift[:, 1] = (torch.rand(b) * 2 - 1) * self._mount_lateral_range
                dyaw = (torch.rand(b) * 2 - 1) * self._mount_yaw_range
                spin = Pose.create_from_pq(q=rc.axis_angle_to_quaternion(
                    torch.stack([torch.zeros(b), torch.zeros(b), dyaw], dim=1)))
                peg_axis = rc.quaternion_to_matrix(self._nominal_seated.q[env_idx])[:, :, 2]
                dclock = (torch.rand(b) * 2 - 1) * self._mount_clock_range
                clock = Pose.create_from_pq(
                    q=rc.axis_angle_to_quaternion(peg_axis * dclock[:, None]))

                place = Pose.create_from_pq(p=hub0 + shift) * spin
                back = Pose.create_from_pq(p=-hub0)
                leg_pose = (place * back) * self._mount_nominal[env_idx]
                hub_pose = (place * clock * back) * self._mount_nominal[env_idx]

                # --- the wheel starts on the NOMINAL axis, backed off. The
                # robot's start is fixed; the mount's perturbation is the error
                # to correct.
                nominal = self._nominal_seated[env_idx]
                axis = rc.quaternion_to_matrix(nominal.q)[:, :, 2]
                wheel_start = Pose.create_from_pq(
                    p=nominal.p + axis * self._start_backoff, q=nominal.q)

            self.mount_leg.set_pose(leg_pose)
            self.mount_hub.set_pose(hub_pose)
            self.wheel.set_pose(wheel_start)
            self.wheel.set_linear_velocity(torch.zeros((b, 3)))
            self.wheel.set_angular_velocity(torch.zeros((b, 3)))

            # --- put the arm on it. The grasp is placed analytically and the
            # fingers are set straight to the closed width: nothing has to be
            # simulated to close a hand whose target is known.
            tcp_target = wheel_start * self.robot_spec.grasp_in_wheel
            qpos = self._solve_reset_qpos(tcp_target, env_idx)
            self.agent.robot.set_qpos(qpos)
            self.agent.robot.set_qvel(torch.zeros_like(qpos))

            self._was_grasped[env_idx] = 1.0
            if self.residual_history > 0:
                self._residual_hist[env_idx] = 0.0
                self._cmd_seated = None
                self._prev_tcp_seated = None

    # ------------------------------------------------- reset IK (doc 5 / 5.1)
    def _canonical_reset_qpos(self, tcp_target: Pose, env_idx: torch.Tensor) -> torch.Tensor:
        """doc 5: the environment's own LM solve from the fixed seed. Returns
        the full qpos (arm + gripper at the grasp closure), raising if the
        solution leaves the joint limits."""
        b = len(env_idx)
        n = self._arm_dof
        qpos = torch.tensor(
            self.robot_spec.ik_seed_arm_qpos + self.robot_spec.grasp_gripper_qpos,
            dtype=torch.float32, device=self.device).repeat(b, 1)
        root = Pose.create(self.agent.robot.root.pose.raw_pose[env_idx])
        kin = self.agent.controller.controllers["arm"].kinematics
        target_at_root = root.inv() * tcp_target
        for _ in range(self._ik_iterations):
            qpos[:, :n] = kin.compute_ik(
                pose=target_at_root, q0=qpos, is_delta_pose=False,
                solver_config={"type": "levenberg_marquardt", "alpha": 0.5})

        lim = self.agent.robot.get_qlimits()[env_idx]
        over = (qpos < lim[..., 0] - 1e-4) | (qpos > lim[..., 1] + 1e-4)
        if bool(over.any()):
            j = int(over.any(dim=0).nonzero()[0])
            raise RuntimeError(
                f"reset IK returned joint {j + 1} outside its limits "
                f"({float(qpos[over.any(dim=1)][0, j]):.3f} against "
                f"[{float(lim[0, j, 0]):.3f}, {float(lim[0, j, 1]):.3f}]); "
                "the start pose is not reachable from robot_spec.ik_seed_arm_qpos")
        return qpos

    def _solve_reset_qpos(self, tcp_target: Pose, env_idx: torch.Tensor) -> torch.Tensor:
        """Joint state the arm is reset to for a given TCP target. doc 5: the
        canonical branch. WheelMountGripperRandIK-v1 (doc 5.1) overrides this
        to draw a random feasible IK branch."""
        return self._canonical_reset_qpos(tcp_target, env_idx)

    # ------------------------------------------------- the five hole centres
    def hole_centers(self, pose: Pose) -> torch.Tensor:
        rot = rc.quaternion_to_matrix(pose.q)
        return torch.einsum("bij,kj->bki", rot, self._hole_local) + pose.p[:, None, :]

    def hole_errors(self) -> torch.Tensor:
        """Per hole: the offset to its nearest peg, in the seated frame.

        Nearest rather than by index, because the wheel is five-fold symmetric
        and a 72 deg turn is the same assembly. Returned in the seated frame so
        the two components can be told apart: xy is misalignment across the
        pegs, z is how far there is still to go along them.
        """
        holes = self.hole_centers(self.wheel.pose)
        pegs = self.hole_centers(self.seated_pose)
        d = torch.linalg.norm(holes[:, :, None, :] - pegs[:, None, :, :], dim=-1)
        matched = torch.gather(pegs, 1, d.argmin(dim=2)[..., None].expand(-1, -1, 3))
        rot = rc.quaternion_to_matrix(self.seated_pose.q)
        return torch.einsum("bij,bkj->bki", rot.transpose(1, 2), holes - matched)

    def evaluate(self):
        err = self.hole_errors()
        dist = torch.linalg.norm(err, dim=-1)
        lateral = torch.linalg.norm(err[..., :2], dim=-1).max(dim=1).values
        # tilt: angle between the wheel's axis and the peg axis. The wheel is
        # held in fingers and rides up in them under sideways acceleration; a
        # tilted disc cannot enter the pegs however well its centre is aligned.
        rel = self._seated_inv * self.wheel.pose
        tilt = torch.acos(rc.quaternion_to_matrix(rel.q)[:, 2, 2].clamp(-1.0, 1.0))
        # v9 onward (user's decision, 2026-08-18 15:55): success is INSERTION
        # DEPTH -- the least-inserted hole's axial error along the peg axis, i.e.
        # how far the wheel's mating face still is from the hub at its worst
        # point. 8 mm on a 40 mm peg is 80% inserted; the pegs are then already
        # through the 30 mm disc. A coarse lateral gate only rejects nonsense
        # (a wheel that slid past the hub sideways). Both other distances are
        # still reported for the probes.
        depth = err[..., 2].abs().max(dim=1).values
        # v11: physical-consistency check. A peg that is >= 15 mm inside the
        # disc's axial extent (|axial| < 25 mm of the 40 mm peg) yet >= 8 mm off
        # its hole centre is inside disc material -- the sim let it tunnel
        # (full-speed entry, measured in tmp/entry_pen_test.py). v10 learned to
        # exploit exactly this: 60/64 deterministic rollouts penetrated and 32
        # of them counted as 'success' with the wheel 7 mm off and rotated 40
        # deg in the fingers. Penetrating states are not success and their
        # depth is read as the peg-tip level so the reward pays nothing for it.
        per_hole_lat = torch.linalg.norm(err[..., :2], dim=-1)
        penetrating = ((err[..., 2].abs() < self._pen_axial) & (per_hole_lat > self._pen_lateral)).any(dim=1)
        depth = torch.where(penetrating, torch.clamp(depth, min=PEG_LENGTH), depth)
        return dict(
            success=(depth <= self._success_depth) & ~penetrating,
            worst_depth=depth,
            penetrating=penetrating,
            worst_hole_dist=dist.max(dim=1).values,
            worst_align_dist=lateral,
            tilt=tilt,
            is_grasped=self.agent.is_grasping(self.wheel),
        )

    # ----------------------------------------------------------------- reward
    #: doc 5.4: weight of the per-step action penalty, charged everywhere
    #: including after success. doc 5/5.1/5.2 ran at 0.5. NOTE it is charged on
    #: the SCALED action (metres/radians), so a full six-axis command costs
    #: sum(a^2) = 0.938 -- much less than the normalised action suggests.
    _action_penalty = 0.5

    def compute_dense_reward(self, obs, action, info):
        grasped = info["is_grasped"].float()
        d_align = info["worst_align_dist"]
        d_hole = info["worst_hole_dist"]
        tilt = info["tilt"]

        # Once the pegs are entering the holes, the geometry holds the alignment
        # and the term is paid in full regardless of the millimetre-level jitter
        # contact causes -- otherwise touching the pegs is punished and the policy
        # parks just short of them.
        align = 1.5 * (1 - torch.tanh(self._align_scale_coarse * d_align)) \
            + 1.5 * (1 - torch.tanh(self._align_scale_fine * d_align))
        # doc 5.5: the full-credit shortcut now requires the wheel to be
        # LATERALLY INSIDE the holes, not merely near the tips. Paying 3.0 for
        # any pose past the tips removed the lateral gradient exactly where the
        # millimetres matter: 5.4's failures park against the peg faces 13.8 mm
        # off centre (clearance 4.28 mm) because correcting laterally paid
        # ~0.03/mm there -- less than the action penalty. Entering still gets
        # full credit, so contact jitter is not punished (the v7 reason for the
        # shortcut) and the policy is not pushed to park short of the pegs.
        entering = (d_hole <= self._align_until) & (d_align <= self._success_lateral)
        align = torch.where(entering, torch.full_like(align, 3.0), align)
        coarse = 2.5 * (1 - torch.tanh(self._insert_scale_coarse * d_hole))
        # v10: the fine term is paid on the SAME quantity success is judged on
        # (insertion depth), with no alignment gate and no tilt/centred factor.
        # Under v9 the fine term was multiplied to ~0 exactly where success was
        # claimed (imperfect seat: square 0.4, centred 0.4, 2 mm gate unmet), so
        # the shaped reward sat at ~4 one step before success and jumped to 20
        # after -- a cliff. Returns became bimodal (1600 vs 800 for the same
        # policy depending on whether a post-success wobble broke success), the
        # value function could not fit them, and the policy fell off the cliff
        # every ~0.7 M steps (v9: 0.65 M, 1.4 M, 2.2 M, 3.0 M). Now aligned
        # insertion pays 6.4 at the peg tips -> 8 at the 8 mm line -> 9 seated,
        # and success caps at 10: the reference PegInsertionSide shape (shaped
        # ceiling 10, reward[success] = 10).
        depth = info["worst_depth"]
        fine = 2.5 * (1 - torch.tanh(self._insert_scale_fine * depth))
        square = torch.exp(-tilt / self._tilt_limit)
        centred = torch.exp(-d_align / self._centred_scale)
        # All of it gated on holding the wheel: position credit means nothing
        # once the wheel is no longer in the hand.
        reward = (align + coarse * square * centred + fine + 1.0 * square) * grasped
        # success caps the shaped part at 10 -- a ceiling, not a jump
        reward = torch.where(info["success"], torch.full_like(reward, self._success_reward), reward)

        if action is not None:
            # Charged everywhere, INCLUDING after success (v10): with the
            # penalty overridden by the success value, the policy flailed after
            # inserting, pried the wheel out (and through the pegs), and made
            # its own returns bimodal.
            reward = reward - self._action_penalty * (action[:, :6] ** 2).sum(dim=-1)
            dropped = (self._was_grasped > 0.5) & (info["is_grasped"] == False)
            reward = reward - self._drop_penalty * dropped.float()
            self._was_grasped = info["is_grasped"].float()
        return reward

    # ---------------------------------------------------------------- rendering
    def render_rgb_array(self, camera_name: str = None):
        """Each tile of the eval video carries its own reward and success flag;
        which of 32 environments are succeeding cannot be read off the pictures."""
        images = super().render_rgb_array(camera_name)
        if images is None:
            return images
        info = self.evaluate()
        reward = self.compute_dense_reward(None, None, info).cpu().numpy()
        success = info["success"].cpu().numpy()
        frames = images.cpu().numpy().astype(np.uint8).copy()
        for i in range(frames.shape[0]):
            ok = bool(success[i])
            cv2.putText(frames[i], f"r {reward[i]:5.2f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frames[i], f"r {reward[i]:5.2f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            # success in bright green on a filled black box, thick, so it reads
            # across a 7x5 grid of tiles at a glance
            label = f"success {int(ok)}"
            colour = (0, 255, 0) if ok else (255, 255, 255)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(frames[i], (6, 34), (14 + tw, 42 + th), (0, 0, 0), -1)
            cv2.putText(frames[i], label, (10, 38 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2, cv2.LINE_AA)
        return torch.from_numpy(frames).to(images.device)

    # ------------------------------------------------------------ observation
    def _get_obs_agent(self):
        """No proprioception. qpos and qvel are absolute -- the same relative
        pose maps to completely different joint angles depending on where the
        mount sits in the workspace, so keeping them would tie the policy to the
        region it was trained in. Everything the policy sees is relative."""
        return dict()

    #: doc 5.3: number of past (commanded - actual) EE residuals in the obs.
    #: 0 keeps the doc-5 observation exactly (7 numbers). Measured and REJECTED
    #: as a fix for configuration blindness -- the residual is ~96% a copy of
    #: the command (the arm realises ~4% of a commanded delta per control step)
    #: and the configuration-dependent part is 1-2%. Kept as an option.
    residual_history: int = 0

    def _get_obs_extra(self, info: dict):
        rel = self._seated_inv * self.agent.tcp.pose
        obs = dict(tcp_pose=torch.cat([rel.p, rel.q], dim=-1))
        if self.residual_history > 0:
            self._update_residual()
            obs["ee_residual"] = self._residual_hist.reshape(self.num_envs, -1)
        return obs

    def _update_residual(self):
        """Push (commanded - actual) EE motion of the step that just ran."""
        step = int(self.elapsed_steps.max()) if torch.is_tensor(self.elapsed_steps) else int(self.elapsed_steps)
        if step == self._residual_step:
            return
        self._residual_step = step
        if self._cmd_seated is None or self._prev_tcp_seated is None:
            return
        cur = self._seated_inv * self.agent.tcp.pose
        dp = cur.p - self._prev_tcp_seated.p
        dq = rc.quaternion_multiply(cur.q, rc.quaternion_invert(self._prev_tcp_seated.q))
        actual = torch.cat([dp, rc.quaternion_to_axis_angle(dq)], dim=-1)
        resid = self._cmd_seated - actual
        resid[:, :3] = resid[:, :3] / self._action_scale
        resid[:, 3:6] = resid[:, 3:6] / self._action_scale_rot
        self._residual_hist = torch.roll(self._residual_hist, shifts=1, dims=1)
        self._residual_hist[:, 0] = resid.clamp(-5.0, 5.0)

    # ---------------------------------------------------------------- action
    def _step_action(self, action):
        """The policy acts in the seated frame; the controller wants the root
        frame. Rotating here is what makes the same observation mean the same
        command whatever the mount's orientation -- without it, an identical
        observation would need a different action for every clocking angle, and
        the policy could only tell them apart through joint angles it no longer
        sees. The gripper column is overwritten: the wheel starts held and the
        hand never opens."""
        if action is not None and not isinstance(action, dict):
            action = common.to_tensor(action, device=self.device).clone()
            if action.dim() == 1:
                action = action[None]
            root_from_seated = torch.bmm(
                rc.quaternion_to_matrix(self.agent.robot.root.pose.q).transpose(1, 2),
                rc.quaternion_to_matrix(self.seated_pose.q))
            # doc 5.8.1.2: keep the policy's own (seated-frame, unscaled) command;
            # get_reward receives the rotated, scaled one returned below
            self._act_seated = action[:, :6].clone()
            scaled = action[:, :6].clone()
            scaled[:, :3] *= self._action_scale
            scaled[:, 3:6] *= self._action_scale_rot
            action[:, :3] = torch.bmm(root_from_seated, scaled[:, :3, None]).squeeze(-1)
            action[:, 3:6] = torch.bmm(root_from_seated, scaled[:, 3:6, None]).squeeze(-1)
            action[:, 6] = self.robot_spec.closed_gripper_action
            if self.residual_history > 0:
                self._cmd_seated = scaled.clone()
                self._prev_tcp_seated = self._seated_inv * self.agent.tcp.pose
        return super()._step_action(action)


@register_env("KinovaWheelMountGripperGlobal-v1", max_episode_steps=300)
class WheelMountGripperGlobalEnv(WheelMountGripperEnv):
    """Global-policy baseline (doc 7.1): the arm starts every episode at
    s_home with the wheel already in hand, and the mount is sampled uniformly
    over the whole doc-7 task region instead of the tol box around nominal.
    Observations, actions, reward and success are inherited unchanged -- the
    policy already sees only seated-frame relative quantities, so nothing but
    the reset distribution differs. The pinned ``mount_pose`` option still
    routes to the parent, so snapshot export and the rollout worker behave
    identically on this class.
    """

    # s_home comes from the robot table (RobotSpec.home_arm_qpos); for Panda
    # it is the `lifted` group state of maniskill_panda_moveit_config and the
    # doc-7.1 smoke test asserts the two stay equal joint for joint.
    @property
    def _home_qpos(self) -> List[float]:
        return list(self.robot_spec.home_arm_qpos)

    # Task region, doc 7 v3.8 final, given there in the reference frame
    # (panda_link0): x [0.25, 0.85], y +-0.70, yaw +-48 deg, clock +-36 deg.
    # The env works in world coordinates and the base sits at world
    # (-0.615, 0, 0), so world x = reference x - 0.615.
    _region_x = (0.25 - 0.615, 0.85 - 0.615)
    _region_y = (-0.70, 0.70)
    _region_yaw = np.deg2rad(48.0)
    _region_clock = np.deg2rad(36.0)

    def _home_tcp_in_root(self) -> Pose:
        """TCP pose at s_home, in the robot root frame -- computed once.

        s_home is a constant, so this is a constant too. It is derived rather
        than written down so a change to the SRDF group state cannot silently
        leave the wheel hanging at the old spot. Both backends are handled:
        physx_cuda's Kinematics carries a pytorch_kinematics chain, physx_cpu's
        carries a Pinocchio model, and only one of the two exists on any given
        instance.
        """
        cached = getattr(self, "_home_tcp_cache", None)
        if cached is not None:
            return cached
        kin = self.agent.controller.controllers["arm"].kinematics
        q = torch.tensor([self._home_qpos], dtype=torch.float32)
        if getattr(kin, "pk_chain", None) is not None:
            mat = kin.pk_chain.forward_kinematics(
                q.to(kin.device)).get_matrix().to(self.device)
            pose = Pose.create_from_pq(
                p=mat[:, :3, 3], q=rc.matrix_to_quaternion(mat[:, :3, :3]))
        else:
            full = torch.zeros((1, self.agent.robot.max_dof), dtype=torch.float32)
            full[0, :self._arm_dof] = q[0]
            kin.pmodel.compute_forward_kinematics(full[0].numpy())
            link_index = kin.articulation.links.index(kin.end_link)
            sp = kin.pmodel.get_link_pose(link_index)
            pose = Pose.create_from_pq(
                p=torch.tensor([sp.p], dtype=torch.float32, device=self.device),
                q=torch.tensor([sp.q], dtype=torch.float32, device=self.device))
        self._home_tcp_cache = pose
        return pose

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        if options.get("mount_pose") is not None:
            return super()._initialize_episode(env_idx, options)
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self.agent.robot.set_pose(self.robot_spec.base_pose)

            # --- mount anywhere in the task region; the composition about the
            # hub point is the parent's, only the sampling ranges differ.
            hub0 = self._nominal_seated.p[env_idx]
            shift = torch.zeros((b, 3))
            shift[:, 0] = self._region_x[0] - hub0[:, 0] \
                + torch.rand(b) * (self._region_x[1] - self._region_x[0])
            shift[:, 1] = self._region_y[0] - hub0[:, 1] \
                + torch.rand(b) * (self._region_y[1] - self._region_y[0])
            dyaw = (torch.rand(b) * 2 - 1) * self._region_yaw
            spin = Pose.create_from_pq(q=rc.axis_angle_to_quaternion(
                torch.stack([torch.zeros(b), torch.zeros(b), dyaw], dim=1)))
            peg_axis = rc.quaternion_to_matrix(
                self._nominal_seated.q[env_idx])[:, :, 2]
            dclock = (torch.rand(b) * 2 - 1) * self._region_clock
            clock = Pose.create_from_pq(
                q=rc.axis_angle_to_quaternion(peg_axis * dclock[:, None]))
            place = Pose.create_from_pq(p=hub0 + shift) * spin
            back = Pose.create_from_pq(p=-hub0)
            self.mount_leg.set_pose((place * back) * self._mount_nominal[env_idx])
            self.mount_hub.set_pose(
                (place * clock * back) * self._mount_nominal[env_idx])

            # --- arm straight to s_home: a fixed joint state, no IK and no
            # failure branch.
            qpos = torch.tensor(
                self._home_qpos + self.robot_spec.grasp_gripper_qpos,
                dtype=torch.float32).repeat(b, 1)
            self.agent.robot.set_qpos(qpos)
            self.agent.robot.set_qvel(torch.zeros_like(qpos))

            # --- the wheel hangs on that hand: FK of the fixed home state
            # (root frame), then out through the grasp. The FK chain is the
            # same one IK uses, so the wheel lands where the controller
            # believes the TCP is.
            tcp_in_root = self._home_tcp_in_root()
            root = Pose.create(self.agent.robot.root.pose.raw_pose[env_idx])
            tcp = root * Pose.create_from_pq(
                p=tcp_in_root.p.repeat(b, 1), q=tcp_in_root.q.repeat(b, 1))
            wheel_start = tcp * self.robot_spec.grasp_in_wheel.inv()
            self.wheel.set_pose(wheel_start)
            self.wheel.set_linear_velocity(torch.zeros((b, 3)))
            self.wheel.set_angular_velocity(torch.zeros((b, 3)))

            self._was_grasped[env_idx] = 1.0
            if self.residual_history > 0:
                self._residual_hist[env_idx] = 0.0
                self._cmd_seated = None
                self._prev_tcp_seated = None

    # The parent's render camera frames the nominal mount from 0.6 m away --
    # right for a task that always happens in one spot, useless here where the
    # mount lands anywhere in world x [-0.365, 0.235] x y +-0.70. Pull back to
    # 1.7 m and aim at the midpoint between the robot base (world -0.615) and
    # the far edge of the region, so the arm and every mount pose stay in frame.
    @property
    def _default_human_render_camera_configs(self):
        return CameraConfig(
            "render_camera",
            sapien_utils.look_at(eye=[1.25, 1.05, 1.55], target=[-0.18, 0.0, 0.02]),
            512, 512, 1, 0.01, 100)

    def compute_dense_reward(self, obs, action, info):
        base = super().compute_dense_reward(obs, action, info)
        d_hole = info["worst_hole_dist"]
        transit = 2.0 * (1 - torch.tanh(1.5 * d_hole))
        return base + transit * info["is_grasped"].float()
