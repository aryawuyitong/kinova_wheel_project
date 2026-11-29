"""One arm, the wheel and the mount: slide the wheel onto the mount's five pegs.

The wheel is part of the arm rather than held in a gripper. Its nominal start is
backed off 7 cm along the nominal peg axis; mount randomization can change its
actual initial alignment and clearance. The legacy profile preserves the
original randomization and observation bias. Nominal and small diagnostic
profiles isolate geometry/control from the larger reset distribution.

Success is measured on the five bolt hole centres: every hole has to sit on a
peg. The wheel is five-fold symmetric, so a hole is matched to its nearest peg
rather than by index -- turning the wheel 72 deg is the same assembly.
"""

from typing import Union

import cv2
import numpy as np
import sapien
import sapien.physx as physx
import torch
from transforms3d.euler import euler2quat
from transforms3d.quaternions import mat2quat, quat2mat

from pathlib import Path
from ..experiment_config import resolve_profile
from ..robots.kinova_gen3_robotiq_2f85 import KinovaGen3Wheel
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.geometry import rotation_conversions as rc
from mani_skill.utils.structs import Pose
from mani_skill.utils.structs.types import GPUMemoryConfig, SimConfig

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "custom" / "wheel_and_mount"
MM = 0.001  # the STLs are in millimetres

# IN THE MOUNT'S OWN FRAME (= the wheel_mount.stl frame, whose origin sits in a
# corner of the foot). Hub axis measured off the mesh: on the peg root plane,
# above the middle of the foot, at half the wheel diameter.
HUB_IN_MOUNT = [0.077, 0.033, 0.125]
# IN THE MOUNT'S OWN FRAME. Seated wheel orientation. Rx(-90 deg) lays the wheel
# axis (its +Z, the grip stick) along the pegs; that alone maps the wheel's hole
# ring to angle -phi while the pegs sit at +phi, so the pattern lands half a
# pitch out. The extra 36 deg spin about the wheel axis puts each hole on a peg.
# Established by pushing the wheel on physically: at this orientation it travels
# the full 150 mm, at 0 / +-18 / 72 deg it jams 40 mm short.
WHEEL_SEATED_IN_MOUNT_Q = [0.67249851, -0.67249851, 0.21850801, 0.21850801]

# IN THE WORLD FRAME. Where the mount's frame is placed: the pose of the STL
# origin, not of the hub. Yawed 90 deg so the pegs (mesh +Y) point world -X,
# back at the robot; the position is then whatever puts the hub axis at world
# [0.05, 0, 0.125] -- inside the arm's comfortable reach, so it works upright
# instead of stretched out. Move the mount by editing this alone: the seated
# pose is derived from it at reset, nothing else hardcodes world coordinates.
MOUNT_POSE = sapien.Pose(p=[0.083, -0.077, 0.0], q=euler2quat(0, 0, np.pi / 2))
# The seated wheel orientation in WORLD terms at the nominal mount pose. Needed
# before the scene exists, to place the wheel's shapes on the end effector.
WHEEL_SEATED_WORLD_Q = (MOUNT_POSE * sapien.Pose(q=WHEEL_SEATED_IN_MOUNT_Q)).q

# IN THE WHEEL'S OWN FRAME. The five bolt hole centres, at mid-thickness of the
# disc: bolt circle radius 30 mm, first hole at 12 o'clock, then every 72 deg.
# Success and both reward stages are measured on these five points -- two points
# on the wheel axis would catch a tilt but not a rotation about the axis, and 2
# deg of that is already enough to jam the insertion.
# The end effector frame sits on the wheel's mating face and the wheel's own +Z
# runs back along -Z of it: a half turn about X. Matched by kinova_gen3_wheel.urdf.
WHEEL_IN_TCP = sapien.Pose(q=[0.0, 1.0, 0.0, 0.0])

HOLE_CENTERS_IN_WHEEL = [
    [0.030 * np.cos(np.radians(90 + i * 72)),
     0.030 * np.sin(np.radians(90 + i * 72)),
     0.015]
    for i in range(5)
]


@register_env("KinovaWheelMountFixed-v1", max_episode_steps=200)
class KinovaWheelMountFixedEnv(BaseEnv):
    SUPPORTED_ROBOTS = ["kinova_wheel_gen3_fixed"]
    SUPPORTED_REWARD_MODES = ["dense"]
    agent: KinovaGen3Wheel

    # The explanatory measurements below were inherited from the starter's
    # Panda fixed-wheel design. They are design history, not Kinova validation.

    # IK seed computed from the Kinova URDF for the nominal fixed-wheel start pose.
    # Recompute it if the wheel joint, TCP, mount pose, or start backoff changes.
    _ik_seed_qpos = [0.9053041, 2.0541141, 1.8281287, -2.1735203,0.5169468, 1.3113204, -2.4326812]

    # Initial distance from the seated wheel pose along the peg axis, in meters.
    # Use 0.07 as a baseline; revisit the distance after reset validation.
    _start_backoff = 0.07
    _ik_iterations = 20

    # Randomize the fixed mount as a single rigid assembly.
    _mount_xy_range = 0.10
    _mount_yaw_range = np.deg2rad(15)

    # Perception bias: the frame the policy sees is not quite the true one. Drawn
    # once per episode and held there, because that is what a miscalibrated camera
    # or fixture does -- it leans the same way all episode. Redrawing it every step
    # would model sensor jitter, which averaging removes and nothing is learned
    # from. It biases the observation only: success and reward stay on the true
    # geometry, so the policy has to actually seat the wheel to be paid.
    #
    # The sizes are all past the 0.78 mm clearance: 2 mm in the plane on its own
    # is nearly three times it, and a degree of clocking moves each hole 0.52
    # mm around the bolt circle. Driving to where the policy believes the hole is
    # therefore lands the peg on solid plate, and the only way through is to press
    # on and feel around -- which the observation supports without any force
    # sensing, since the past actions and the past poses disagree exactly when
    # something is in the way.
    _percept_xy_bias = 0.002
    _percept_yaw_bias = np.deg2rad(1)
    _percept_clock_bias = np.deg2rad(1)

    # Success and reward tolerances. Convex decomposition turns each round hole
    # into a polygon, so the clearance depends on direction. Measured on this mesh
    # (tmp/hole_play.py): 0.78 mm guaranteed in every direction, and a seated wheel
    # can sit as far as 1.13 mm off centre laterally in the best direction with all
    # five pegs still in. Anything derived from clearance uses 0.78, not the
    # nominal 1.5.
    #
    # A single coupled 3D distance rather than separate axial and lateral limits.
    # The floor it could have is 1.13 mm -- a seated wheel resting at its extreme
    # legal lateral offset is already that far from centred, so anything tighter
    # would count an assembled wheel as a failure. 5 mm sits well above that floor
    # and asks for 83% of the hole engaged; what it costs is that the last few
    # millimetres of seating are not required.
    _success_dist = 0.005          # how close to fully seated counts as done
    _align_gate = 0.002            # ~3x the real clearance
    # Two tanh scales per stage, not one. The distances span three orders of
    # magnitude -- 0.25 m at the start, 0.7 mm at the end -- and a single tanh
    # cannot slope across that: scale 50 is flat above 2 cm (measured: 0.0008 of
    # a possible 3), scale 5 is flat below a few mm. So each stage carries a
    # coarse term that shapes the approach and a fine one that shapes the fit.
    _align_scale_coarse = 5.0
    _align_scale_fine = 50.0
    # 5, and the coarse half of the insertion term is NOT gated on alignment.
    # Gating all of it was a mistake that only showed once the action scale came
    # down: the alignment term pays for lining up regardless of distance, so a
    # policy could park 250 mm out, line up to 2.2 mm, collect 2.82 of the 3
    # points on offer, and sit there -- the gate wants 2 mm and closing the last
    # 0.2 mm of it earns nothing until it opens. Measured, that is exactly what
    # happened: lateral 2.2 mm at step 50 and still 79 mm of axial left at step
    # 200, creeping in at 0.85 mm a step against a 4 mm ceiling. Paying for axial
    # progress ungated fixes it, and it cannot be farmed: the pegs are in the way,
    # so the only way to get axially close is to be lined up and going in.
    _insert_scale_coarse = 5.0
    # 100, raised with the success threshold: at scale 20 the insertion term moves
    # by 0.03 of a possible 5 between 1 mm and 0.5 mm, so the last millimetre --
    # exactly the part the criterion now judges -- had no slope to climb.
    _insert_scale_fine = 100.0

    # How many past (pose, action) pairs the policy sees. 16, not 4: the episode's
    # perception bias is fixed and unobservable, so the only way to work out which
    # way it points is from the history -- when the wheel is up against the plate,
    # the motion that was commanded and the motion that happened stop agreeing,
    # and the gap points at the bias. Four steps is 16 mm of trajectory at this
    # action scale and only carries that signal while contact lasts; 16 steps is
    # enough of a window to read it.
    _obs_horizon = 16

    # The last few observation entries go to the critic alone: the true relative
    # pose (7) and the two true distances the reward is computed from (2). The
    # actor never sees them -- at deployment there is no such thing -- but the
    # critic is only ever used to estimate advantages during training, and without
    # them it cannot do that job here. Two episodes can present the actor with an
    # identical observation and pay completely different returns, purely because
    # one drew a 0.3 mm bias and the other a 1.8 mm one. That variance is not
    # reducible from the actor's inputs, and it lands exactly on the states that
    # decide success.
    # How many past command-versus-motion residuals the policy sees. The residual
    # is what the wheel being blocked looks like from proprioception alone: the
    # controller realises about 37% of any command it is given in free space, so
    # a step commanded 10 mm along +X moves 3.6 mm along +X. Pressed against the
    # plate the same command moves 0.1 mm, and some of it comes out sideways.
    # Subtracting the command from the motion leaves a vector that says both that
    # something is in the way and which way it is pushing back -- and the way it
    # pushes back is the direction of the perception bias, which is the one thing
    # the policy needs and cannot see.
    #
    # It is not a force reading. Both terms are things the robot has at
    # deployment: the command is its own, and the motion comes from the joint
    # encoders through forward kinematics. The information was already in the
    # observation, spread across 16 past poses and 16 past actions; nine million
    # steps of training never extracted it, so it is handed over pre-subtracted.
    #
    # 8 rather than 16: the signal only exists during the steps that are actually
    # in contact, so a longer window is mostly padding.
    _residual_horizon = 8

    critic_extra_dim = 9

    def __init__(
        self, *args, robot_uids="kinova_wheel_gen3_fixed",
        experiment_profile="legacy", diagnostic_cameras=False, **kwargs,
    ):
        # Resolve before BaseEnv constructs the scene and performs its reset.
        # Legacy intentionally creates no instance parameter overrides.
        for attribute, value in resolve_profile(experiment_profile).items():
            setattr(self, attribute, value)
        if not isinstance(diagnostic_cameras, bool):
            raise TypeError("diagnostic_cameras must be a bool")
        self.experiment_profile = experiment_profile
        self.diagnostic_cameras = diagnostic_cameras
        kwargs.setdefault("control_mode", "pd_ee_delta_pose")
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def experiment_config(self):
        """Return the current effective settings, with explicit units.

        Reading values from the instance also records legacy scripts' existing
        process-local class overrides instead of reporting assumed defaults.
        """
        return {
            "schema_version": 1,
            "profile": self.experiment_profile,
            "diagnostic_cameras": self.diagnostic_cameras,
            "start_backoff_m": float(self._start_backoff),
            "mount_xy_range_m": float(self._mount_xy_range),
            "mount_yaw_range_rad": float(self._mount_yaw_range),
            "percept_xy_bias_m": float(self._percept_xy_bias),
            "percept_yaw_bias_rad": float(self._percept_yaw_bias),
            "percept_clock_bias_rad": float(self._percept_clock_bias),
            "action_scale": float(self._action_scale),
            "obs_horizon": int(self._obs_horizon),
            "residual_horizon": int(self._residual_horizon),
            "critic_extra_dim": int(self.critic_extra_dim),
            "ik_iterations": int(self._ik_iterations),
        }

    @property
    def _default_sim_config(self):
        # The wheel's collider is ~530 convex pieces -- about 100x what a
        # ManiSkill task usually carries -- so every GPU physics buffer that
        # scales with shape and contact count has to be raised. The pair
        # capacities are deliberately left alone: each parallel scene allocates
        # its own copy, and inflating those is what took the process down.
        return SimConfig(
            gpu_memory_config=GPUMemoryConfig(
                collision_stack_size=2_100_000_000,  # just under the 2^31 - 1 ceiling
                                                # this field can hold. Measured with the
                                                # wheel engaged on the pegs, the peak
                                                # demand is 1.87 GB at 128 envs and
                                                # 2.15 GB at 512, so 512 cannot be
                                                # served at all: past the ceiling the
                                                # request comes back as a negative
                                                # number. Undersized, PhysX drops
                                                # contacts silently and parts pass
                                                # through each other, which is why the
                                                # env count is capped rather than the
                                                # overflow tolerated.
                max_rigid_patch_count=2**22,    # 2**18 default; 4M is the value
                                                # NVIDIA recommends for this overflow
                max_rigid_contact_count=2**22,  # 2**19 default; 2.1M needed at 512 envs
                temp_buffer_capacity=2**27,     # 2**24 default
                heap_capacity=2**28,            # 2**26 default
            )
        )

    @property
    def _default_sensor_configs(self):
        return [
            CameraConfig(
                "base_camera",
                sapien_utils.look_at(eye=[0.4, 0.4, 0.5], target=[0.05, 0.0, 0.08]),
                128, 128, np.pi / 2, 0.01, 100,
            )
        ]

    @property
    def _default_human_render_camera_configs(self):
        overview = CameraConfig(
            "render_camera",
            sapien_utils.look_at(eye=[0.55, 0.55, 0.45], target=[0.05, 0.0, 0.08]),
            512, 512, 1, 0.01, 100,
        )
        if not self.diagnostic_cameras:
            return overview
        # Fixed world views make runs comparable. Both cover the legacy mount
        # translation bounds rather than following the true target each step.
        return [
            overview,
            CameraConfig(
                "diagnostic_front",
                sapien_utils.look_at(
                    eye=[-0.36, -0.20, 0.30], target=[0.05, 0.0, 0.125]
                ),
                512, 512, 0.85, 0.01, 100,
            ),
            CameraConfig(
                "diagnostic_side",
                sapien_utils.look_at(
                    eye=[0.08, -0.48, 0.26], target=[0.025, 0.0, 0.125]
                ),
                512, 512, 0.75, 0.01, 100,
            ),
        ]

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(env=self)
        self.table_scene.build()

        # Both meshes share the mount frame and form one fixed assembly.
        builder = self.scene.create_actor_builder()
        for mesh in ("wheel_mount_leg.stl", "wheel_mount_hub.stl"):
            mesh_path = str(ASSETS / mesh)
            builder.add_nonconvex_collision_from_file(
                filename=mesh_path, scale=[MM] * 3
            )
            builder.add_visual_from_file(filename=mesh_path, scale=[MM] * 3)
        builder.initial_pose = MOUNT_POSE
        self.mount = builder.build_kinematic(name="wheel_mount")

        self._hole_local = common.to_tensor(HOLE_CENTERS_IN_WHEEL, device=self.device)
        # Nominal poses as device tensors, once. Built from the raw numbers
        # rather than from the sapien.Pose so they land on the sim's device.
        n = self.num_envs
        self._mount_nominal = Pose.create_from_pq(
            p=common.to_tensor(MOUNT_POSE.p, device=self.device).repeat(n, 1),
            q=common.to_tensor(MOUNT_POSE.q, device=self.device).repeat(n, 1),
        )
        # seated_pose is a persistent (num_envs,) buffer: reset can be partial,
        # and reassigning it there would leave it sized to the subset while
        # everything else stays full width.
        self._nominal_seated = self._mount_nominal * Pose.create_from_pq(
            p=common.to_tensor(HUB_IN_MOUNT, device=self.device).repeat(n, 1),
            q=common.to_tensor(WHEEL_SEATED_IN_MOUNT_Q, device=self.device).repeat(n, 1),
        )
        self.seated_pose = Pose.create(self._nominal_seated.raw_pose.clone())
        # The frame the policy is told is the seated one. Same buffer discipline:
        # persistent and full width, so a partial reset writes only its own rows.
        self.percept_pose = Pose.create(self._nominal_seated.raw_pose.clone())

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self.agent.robot.set_pose(sapien.Pose([-0.615, 0, 0]))

            # --- 1. the seed the reset IK starts from
            qpos = torch.tensor(self._ik_seed_qpos, dtype=torch.float32).repeat(b, 1)

            # --- 2. randomize the target: the mount, yawed about its own hub
            # axis so the axis stays put and only the peg direction turns
            hub0 = self._nominal_seated.p[env_idx]
            dxy = (torch.rand((b, 2)) * 2 - 1) * self._mount_xy_range
            dyaw = (torch.rand((b,)) * 2 - 1) * self._mount_yaw_range
            spin = Pose.create_from_pq(
                q=rc.axis_angle_to_quaternion(
                    torch.stack([torch.zeros(b), torch.zeros(b), dyaw], dim=1)
                )
            )
            shift = torch.zeros((b, 3))
            shift[:, :2] = dxy
            place = Pose.create_from_pq(p=hub0 + shift) * spin
            back = Pose.create_from_pq(p=-hub0)
            about_hub = place * back

            mount_pose = about_hub * self._mount_nominal[env_idx]
            self.mount.set_pose(mount_pose)

            # where the wheel has to end up, given where the mount now is
            self.seated_pose.raw_pose[env_idx] = (
                mount_pose
                * Pose.create_from_pq(
                    p=torch.tensor(HUB_IN_MOUNT, dtype=torch.float32).repeat(b, 1),
                    q=torch.tensor(WHEEL_SEATED_IN_MOUNT_Q, dtype=torch.float32).repeat(b, 1),
                )
            ).raw_pose

            # --- 3. the wheel starts on the NOMINAL axis, backed off. The robot
            # start is fixed; the perturbation above is the error to correct.
            nominal = self._nominal_seated[env_idx]
            axis = rc.quaternion_to_matrix(nominal.q)[:, :, 2]
            wheel_start = Pose.create_from_pq(
                p=nominal.p + axis * self._start_backoff, q=nominal.q
            )
            # the wheel is the end effector, so back out the frame the IK solves for
            tcp_target = wheel_start * WHEEL_IN_TCP.inv()

            # --- 4. solve the arm onto that end effector pose
            root = Pose.create(self.agent.robot.root.pose.raw_pose[env_idx])
            kin = self.agent.controller.controllers["arm"].kinematics
            target_at_root = root.inv() * tcp_target
            if kin.use_gpu_ik:
                for _ in range(self._ik_iterations):
                    qpos = kin.compute_ik(
                        pose=target_at_root, q0=qpos, is_delta_pose=False,
                        solver_config={"type": "levenberg_marquardt", "alpha": 0.5},
                    )
            else:
                solved = kin.compute_ik(pose=target_at_root, q0=qpos, is_delta_pose=False)
                if solved is None:
                    raise RuntimeError("IK failed for KinovaWheelMountFixed-v1 reset")
                qpos = solved

            # A qpos outside the joint limits is not something to paper over: PhysX
            # corrects it at tens of radians a second and the arm leaves the table.
            # If the IK lands there, the start pose is wrong, so say so.
            lim = self.agent.robot.get_qlimits()[env_idx]
            over = (qpos < lim[..., 0] - 1e-4) | (qpos > lim[..., 1] + 1e-4)
            if bool(over.any()):
                j = int(over.any(dim=0).nonzero()[0])
                raise RuntimeError(
                    f"reset IK returned joint {j + 1} outside its limits "
                    f"({float(qpos[over.any(dim=1)][0, j]):.3f} against "
                    f"[{float(lim[0, j, 0]):.3f}, {float(lim[0, j, 1]):.3f}]); "
                    "the start pose is not reachable from _ik_seed_qpos"
                )
            self.agent.robot.set_qpos(qpos)
            self.agent.robot.set_qvel(torch.zeros_like(qpos))

            # --- 5. the perception bias: what the policy will be told the seated
            # pose is. Drawn once here and left alone for the rest of the episode.
            # Built exactly like the randomization above, at a small size: the
            # believed mount is shifted in the table plane, yawed about the
            # vertical, and clocked about the peg axis. Same shape on purpose --
            # this is an error in where the mount is believed to be, so it has to
            # live in the same degrees of freedom the mount itself moves in.
            hub_true = self.seated_pose.p[env_idx]
            bxy = (torch.rand((b, 2)) * 2 - 1) * self._percept_xy_bias
            byaw = (torch.rand((b,)) * 2 - 1) * self._percept_yaw_bias
            bclock = (torch.rand((b,)) * 2 - 1) * self._percept_clock_bias
            bspin = Pose.create_from_pq(
                q=rc.axis_angle_to_quaternion(
                    torch.stack([torch.zeros(b), torch.zeros(b), byaw], dim=1)
                )
            )
            true_axis = rc.quaternion_to_matrix(self.seated_pose.q[env_idx])[:, :, 2]
            bclock_pose = Pose.create_from_pq(
                q=rc.axis_angle_to_quaternion(true_axis * bclock[:, None])
            )
            bshift = torch.zeros((b, 3))
            bshift[:, :2] = bxy
            bias = (
                Pose.create_from_pq(p=hub_true + bshift)
                * bspin
                * bclock_pose
                * Pose.create_from_pq(p=-hub_true)
            )
            self.percept_pose.raw_pose[env_idx] = (
                bias * Pose.create(self.seated_pose.raw_pose[env_idx])
            ).raw_pose
            # Inverted once per episode rather than per step: the frame is constant
            # within an episode and inverting it every step allocated tensors for
            # every environment, every step.
            self._percept_inv = self.percept_pose.inv()
            self._seated_inv = self.seated_pose.inv()
            self._reset_history(env_idx)

    # ------------------------------------------------- the five hole centres
    @property
    def wheel_pose(self) -> Pose:
        """The wheel rides on the end effector, so its pose is read off it."""
        return self.agent.tcp.pose * WHEEL_IN_TCP

    def hole_centers(self, pose: Pose) -> torch.Tensor:
        """World positions of the five bolt hole centres for a wheel at `pose`."""
        rot = rc.quaternion_to_matrix(pose.q)
        return torch.einsum("bij,kj->bki", rot, self._hole_local) + pose.p[:, None, :]

    def hole_errors(self):
        """Per hole: the offset to its nearest peg, in the seated frame.

        Returned in the seated frame so the two components can be told apart:
        xy is misalignment across the pegs, z is how far there is still to go
        along them. Mixing them is what would let a policy learn to shove.
        """
        holes = self.hole_centers(self.wheel_pose)
        pegs = self.hole_centers(self.seated_pose)
        d = torch.linalg.norm(holes[:, :, None, :] - pegs[:, None, :, :], dim=-1)
        nearest = d.argmin(dim=2)
        matched = torch.gather(
            pegs, 1, nearest[..., None].expand(-1, -1, 3)
        )
        rot = rc.quaternion_to_matrix(self.seated_pose.q)      # (b, 3, 3)
        return torch.einsum("bij,bkj->bki", rot.transpose(1, 2), holes - matched)

    def evaluate(self):
        err = self.hole_errors()
        dist = torch.linalg.norm(err, dim=-1)                  # (b, 5)
        align = torch.linalg.norm(err[..., :2], dim=-1)        # across the pegs
        worst = dist.max(dim=1).values
        worst_align = align.max(dim=1).values
        return dict(
            success=worst <= self._success_dist,
            worst_hole_dist=worst,
            worst_align_dist=worst_align,
        )

    # ----------------------------------------------------------------- reward
    def compute_dense_reward(self, obs, action, info):
        """Two stages. Alignment first, measured only across the pegs; insertion
        only opens up once alignment is inside the gate. Kept apart on purpose:
        the axial distance starts at 0.25 m and the tolerance is 0.78 mm, so in
        one combined term the alignment signal would be invisible."""
        d_align = info["worst_align_dist"]
        align = 1.5 * (1 - torch.tanh(self._align_scale_coarse * d_align)) \
            + 1.5 * (1 - torch.tanh(self._align_scale_fine * d_align))
        reward = align

        aligned = d_align < self._align_gate
        d_hole = info["worst_hole_dist"]
        # coarse: paid always, so closing the 250 mm always pays
        reward = reward + 2.5 * (1 - torch.tanh(self._insert_scale_coarse * d_hole))
        # fine: only once lined up, so the last millimetres reward fit, not shoving
        reward = reward + 2.5 * (
            1 - torch.tanh(self._insert_scale_fine * d_hole)
        ) * aligned.float()

        # 15, and paid every step the wheel stays seated rather than once at the
        # end. Terminating on success and paying a lump sum makes stopping short
        # the better deal: parked just outside the holes the shaped terms are
        # already worth about 7 a step, so at gamma=0.97 hovering is worth 7/0.03
        # = 233, against 10 for going in and ending the episode. The policy took
        # that deal -- measured, its mean action parked 41 mm out and only the
        # exploration noise ever landed an insertion (0.8 success with noise
        # against 0.09 without). So the run that uses this reward also stops
        # terminating on success, and 15 sits above the 8 the shaped terms can
        # ever pay, which makes seated strictly better than parked at every step.
        reward[info["success"]] = 15.0

        # A tax on flailing, charged only near the mount. The policy had found a
        # way to be paid without learning anything: keep the action noise huge
        # (measured std of 0.44/0.29/0.24 in position, which is 22/14/12 mm a
        # step against a 0.78 mm clearance) and let 200 steps of shaking land the
        # wheel by luck. That scores 0.85 with sampled actions and 0.03 with the
        # mean, and PPO has no reason to shrink the noise because the noise is
        # what earns the reward.
        #
        # Charging |a|^2 attacks it at the source: the expected cost of a sampled
        # action is |mu|^2 + sigma^2, so the penalty pushes directly on sigma. It
        # is charged only within 20 mm of seated, because large deliberate actions
        # are exactly right during the 250 mm approach and only become flailing at
        # the fit.
        if action is not None:
            near = info["worst_hole_dist"] < 0.02
            reward = reward - 0.5 * ((action / self._action_scale) ** 2).sum(dim=-1) * near.float()

            # Paying for the search itself. Up against the plate, feeling sideways
            # for the hole earns nothing until the moment it is found, so there is
            # no gradient along the one behaviour the task actually needs. This
            # pays for lateral error that actually closes, and only in the near
            # field where feeling around is the right thing to be doing.
            #
            # It is a difference of a potential, so it telescopes: the total a
            # policy can collect is fixed by where it starts and ends, and dithering
            # back and forth nets zero. The clamp keeps a reset from cashing out as
            # a spike. 200 per metre means closing a millimetre is worth 0.2, next
            # to about 4 a step from the shaped terms.
            progress = (self._prev_align - d_align).clamp(-0.005, 0.005) * 200.0
            reward = reward + progress * near.float()
            self._prev_align.copy_(d_align)
        return reward

    # ------------------------------------------------------------ observation
    # Everything the policy sees is expressed in the seated frame -- the pose the
    # wheel has to reach. Move the mount and the numbers do not change, so what
    # is learned is the insertion, not a place on the table.
    def _reset_history(self, env_idx: torch.Tensor):
        if not hasattr(self, "_hist_pose"):
            self._hist_pose = torch.zeros(
                (self.num_envs, self._obs_horizon, 7), device=self.device
            )
            dim = self.agent.controller.action_space.shape[-1]
            self._hist_action = torch.zeros(
                (self.num_envs, self._obs_horizon, dim), device=self.device
            )
            self._hist_residual = torch.zeros(
                (self.num_envs, self._residual_horizon, dim), device=self.device
            )
            self._prev_tcp = torch.zeros((self.num_envs, 7), device=self.device)
            self._prev_align = torch.zeros((self.num_envs,), device=self.device)
        here = self._ee_in_seated()
        self._hist_pose[env_idx] = here[env_idx][:, None, :].repeat(1, self._obs_horizon, 1)
        self._hist_action[env_idx] = 0.0
        self._hist_residual[env_idx] = 0.0
        self._prev_tcp[env_idx] = self.agent.tcp.pose.raw_pose[env_idx]
        err = self.hole_errors()
        self._prev_align[env_idx] = err[..., :2].norm(dim=-1).max(dim=1).values[env_idx]

    def _ee_in_seated(self) -> torch.Tensor:
        # Expressed in the frame the policy is TOLD is the seated one, which is
        # the true one plus this episode's perception bias. Everything that judges
        # the episode -- hole_errors, evaluate, the reward -- uses seated_pose
        # instead, so being paid still requires actually seating the wheel.
        rel = self._percept_inv * self.agent.tcp.pose
        return torch.cat([rel.p, rel.q], dim=-1)

    def _ee_in_true_seated(self) -> torch.Tensor:
        """The same pose in the frame that actually decides the episode."""
        rel = self._seated_inv * self.agent.tcp.pose
        return torch.cat([rel.p, rel.q], dim=-1)

    # The controller's range is +-0.1 m per step, and the arm actually travels
    # about 40% of what is commanded, so 0.1 is roughly 4 mm of travel a step.
    #
    # It was 0.5, chosen so the 250 mm approach cost only ~12 steps. That turned
    # out to hand the policy a lottery instead of a controller: the action noise
    # is a learned sigma of about 0.44, which at 0.5 scale is a 22 mm random step
    # against a 0.78 mm clearance, and 200 steps of shaking that coarse lands the
    # wheel by luck. Measured, that scored 0.85 with sampled actions and 0.03 with
    # the mean, and no reward change fixed it -- taxing the action helped (0.13 vs
    # 0.03) but never moved the noise, because succeeding by luck pays 15 a step
    # and the tax only costs 0.93.
    #
    # At 0.1 the same sigma is a 4.4 mm step and 0.43 deg of rotation, which is
    # finally inside the 1.49 deg phase tolerance. The search stops being a
    # lottery and the mean has to do the work. The approach now costs about 62 of
    # the 200 steps, which is what lengthening the episode bought.
    _action_scale = 0.1

    def _step_action(self, action):
        # Stash the action for the observation history and scale it down. Reading
        # simulation state here would touch GPU buffers before ManiSkill has
        # fetched them for the step, so the history itself is recorded from
        # _get_obs_extra, where the state has settled.
        if action is not None and not isinstance(action, dict):
            action = common.to_tensor(action, device=self.device)
            if action.dim() == 1:
                action = action[None]
            action = action.clone() * self._action_scale
            self._pending_action = action
        return super()._step_action(action)

    # ---------------------------------------------------------------- rendering
    def render_rgb_array(self, camera_name: str = None):
        """Overlay each environment's metrics on every selected camera tile."""
        images = super().render_rgb_array(camera_name)
        if images is None:
            return images
        info = self.evaluate()
        reward = self.compute_dense_reward(None, None, info).cpu().numpy()
        success = info["success"].cpu().numpy()

        frames = images.cpu().numpy().astype(np.uint8).copy()
        # BaseEnv tiles equal-height camera images from left to right. Resolve
        # the selected configuration so a single-camera render is also labelled
        # at x=0 rather than at that camera's position in the combined image.
        configs = self._human_render_camera_configs
        selected = [
            (name, config) for name, config in configs.items()
            if camera_name is None or name == camera_name
        ]
        x_offset = 0
        tiles = []
        for name, config in sorted(selected, key=lambda pair: pair[1].height, reverse=True):
            tiles.append((name, x_offset))
            x_offset += config.width
        for i in range(frames.shape[0]):
            ok = bool(success[i])
            for name, x_offset in tiles:
                labels = [
                    (f"r {reward[i]:5.2f}", 22, (255, 255, 255)),
                    (f"success {int(ok)}", 46, (60, 200, 60) if ok else (240, 240, 240)),
                ]
                if self.diagnostic_cameras:
                    labels.append((name, 70, (255, 255, 255)))
                for text, row, colour in labels:
                    # Black underlay keeps text readable on either mesh colour.
                    cv2.putText(frames[i], text, (x_offset + 8, row), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(frames[i], text, (x_offset + 8, row), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, colour, 1, cv2.LINE_AA)
        return torch.from_numpy(frames).to(images.device)

    def _residual(self, action: torch.Tensor) -> torch.Tensor:
        """What the arm did, minus what it was told to do.

        Both parts are in the root frame, which is world aligned here. The
        controller's ranges are +-0.1 m and +-0.1 rad per unit of action, and the
        rotation goes the other way -- commanding +1 about x turns the tool -0.221
        deg while commanding +1 along x moves it +3.56 mm (measured). Hence the
        minus sign on the rotation half.
        """
        prev = Pose.create(self._prev_tcp)
        now = self.agent.tcp.pose
        moved_p = now.p - prev.p
        moved_r = rc.quaternion_to_axis_angle(
            rc.quaternion_multiply(now.q, rc.quaternion_invert(prev.q))
        )
        told = torch.cat([action[:, :3] * 0.1, -action[:, 3:] * 0.1], dim=-1)
        return torch.cat([moved_p, moved_r], dim=-1) - told

    def _get_obs_extra(self, info: dict):
        if getattr(self, "_pending_action", None) is not None:
            residual = self._residual(self._pending_action)
            for i in range(self._obs_horizon - 1, 0, -1):
                self._hist_action[:, i].copy_(self._hist_action[:, i - 1])
                self._hist_pose[:, i].copy_(self._hist_pose[:, i - 1])
            for i in range(self._residual_horizon - 1, 0, -1):
                self._hist_residual[:, i].copy_(self._hist_residual[:, i - 1])
            self._hist_action[:, 0].copy_(self._pending_action)
            self._hist_pose[:, 0].copy_(self._ee_in_seated())
            self._hist_residual[:, 0].copy_(residual)
            self._prev_tcp.copy_(self.agent.tcp.pose.raw_pose)
            self._pending_action = None
        # Order matters: the critic-only entries go last, so the training script
        # can hand the actor everything but the final `critic_extra_dim` columns.
        return dict(
            ee_pose=self._ee_in_seated(),
            past_ee_poses=self._hist_pose.flatten(start_dim=1),
            past_actions=self._hist_action.flatten(start_dim=1),
            past_residuals=self._hist_residual.flatten(start_dim=1),
            true_ee_pose=self._ee_in_true_seated(),
            true_dists=torch.stack(
                [info["worst_align_dist"], info["worst_hole_dist"]], dim=-1
            ),
        )
