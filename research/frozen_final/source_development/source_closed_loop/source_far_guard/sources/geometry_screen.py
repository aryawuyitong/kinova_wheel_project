"""Finite estimated-state geometry screening for the Step 3 runtime candidate.

Only declared TCP observations and fixed calibration/CAD are used. This screen
does not inspect an environment, true actor pose, contact, grasp or success flag.
Its finite scenarios and command interpolation are empirical approximations,
not a robust CBF, a continuous sweep certificate or a future-safety guarantee.
"""
from __future__ import annotations

from collections import OrderedDict
import copy
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation


GEOMETRY_SHA256 = "92cbca6116fe35f0b7a404843a4e3290c6674d74e9c2839f693e1344468615de"
CHECKPOINT_SHA256 = "cf1692f82f9ca77038f248b729eb94489a2012cce37c5a00f52960dce3bef4cf"
REFERENCE_EVALUATION = "gripper-nominal-final-policy-20261103T042305.321633Z-58c0c1ae"
SEAT_IN_HUB_P_QWXYZ = (.077, .033, .125, .67249851, -.67249851, .21850801, .21850801)
SWEEP_FRACTIONS = (0., .25, .5, .75, 1.)
OVERLAP_TOLERANCE_MM3 = .001
OVERLAP_KEY = "reference_total_wheel_hub_overlap_mm3"
QUATERNION_NORM_TOLERANCE = 1e-3
CACHE_SIZE = 128


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rotation(pose):
    return Rotation.from_quat(np.asarray(pose, dtype=float)[3:], scalar_first=True)


def _pose(value, name):
    array = np.asarray(value, dtype=float)
    require(array.shape == (7,) and np.isfinite(array).all(), "Invalid " + name + " pose")
    norm = float(np.linalg.norm(array[3:]))
    require(abs(norm-1.) <= QUATERNION_NORM_TOLERANCE, "Non-unit " + name + " quaternion")
    array = array.copy()
    array[3:] /= norm
    return array


def _compose(left, right):
    rl, rr = _rotation(left), _rotation(right)
    return np.r_[left[:3] + rl.apply(right[:3]), (rl*rr).as_quat(scalar_first=True)]


def _inverse(pose):
    rotation = _rotation(pose).inv()
    return np.r_[rotation.apply(-pose[:3]), rotation.as_quat(scalar_first=True)]


def _action(value):
    action = np.asarray(value, dtype=float)
    require(action.shape == (6,) and np.isfinite(action).all(), "Invalid six-arm action")
    require(float(np.max(np.abs(action))) <= 1.000001, "Arm action exceeds normalized bounds")
    return action.copy()


def _calibration(value):
    if isinstance(value, (str, Path)):
        path = Path(value).resolve()
        data = json.loads(path.read_text(encoding="ascii"))
        provenance = {"calibration_path": str(path), "calibration_sha256": _sha(path)}
    else:
        data = copy.deepcopy(value)
        require(isinstance(data, dict), "Calibration must be a JSON object or path")
        canonical = json.dumps(data, sort_keys=True, allow_nan=False).encode("ascii")
        provenance = {"calibration_object_sha256": hashlib.sha256(canonical).hexdigest()}
    calibrated = data["calibration"]
    pose = _pose(list(calibrated["position_TCP_W_m"]) + list(calibrated["quaternion_TCP_W_wxyz"]), "calibrated grasp")
    require(calibrated.get("validation_used_for_fitting") is False,
            "Calibration must explicitly exclude validation fitting")
    envelope = data["empirical_envelope"]
    require(envelope.get("validation_used_for_fitting") is False,
            "Uncertainty envelope must explicitly exclude validation fitting")
    bounds = np.asarray([[envelope["translation_error_tcp_axis_bounds_mm"][axis][key]
                          for key in ("min", "max")] for axis in "xyz"], dtype=float)
    require(bounds.shape == (3, 2) and np.isfinite(bounds).all() and np.all(bounds[:, 0] <= bounds[:, 1]),
            "Invalid empirical translation bounds")
    radius = float(envelope["orientation_geodesic_radius_deg"])
    require(np.isfinite(radius) and 0. <= radius <= 180., "Invalid empirical orientation radius")
    return pose, bounds, radius, provenance


class GeometryScreen:
    """Shared finite geometry check with static fixture, grasp and robot-root calibration."""

    def __init__(self, geometry_module, model, fixture_world_p_qwxyz, calibration_json,
                 robot_root_world_p_qwxyz, source_provenance=None):
        self.geometry = geometry_module
        self.model = model
        self.fixture_world_p_qwxyz = tuple(_pose(fixture_world_p_qwxyz, "fixture"))
        self.robot_root_world_p_qwxyz = tuple(_pose(robot_root_world_p_qwxyz, "robot root"))
        self._fixture = np.asarray(self.fixture_world_p_qwxyz)
        self._fixture_inverse = _inverse(self._fixture)
        self._root = np.asarray(self.robot_root_world_p_qwxyz)
        self._grasp, self._bounds_mm, self._radius_deg, calibration_provenance = _calibration(calibration_json)
        seat_in_hub = _pose(SEAT_IN_HUB_P_QWXYZ, "CAD seat in hub")
        self._hub = _compose(self._fixture, _inverse(seat_in_hub))
        self._world_from_root = _rotation(self._root)
        self._root_from_seat = self._world_from_root.inv() * _rotation(self._fixture)
        self._cache = OrderedDict()
        self.source_provenance = dict(source_provenance or {})
        self.source_provenance.update(calibration_provenance)
        translations = [np.zeros(3)] + [np.asarray(corner, dtype=float)/1000.
                         for corner in itertools.product(*self._bounds_mm)]
        rotations = [Rotation.identity()]
        for axis in np.eye(3):
            for sign in (-1., 1.):
                rotations.append(Rotation.from_rotvec(sign*np.radians(self._radius_deg)*axis))
        grasp_rotation = _rotation(self._grasp)
        self._scenario_grasps = np.asarray([np.r_[self._grasp[:3]+delta,
            (grasp_rotation*orientation).as_quat(scalar_first=True)]
            for delta in translations for orientation in rotations])
        self.parameters = dict(
            screen_type="finite_empirical_estimated_state_geometry",
            overlap_tolerance_mm3=OVERLAP_TOLERANCE_MM3,
            scenario_translations=9, scenario_rotations_per_translation=7,
            scenario_count=len(self._scenario_grasps), sweep_fractions=list(SWEEP_FRACTIONS),
            sampled_states_planned=len(self._scenario_grasps)*len(SWEEP_FRACTIONS),
            rotation_scenario_axes="Calibrated wheel-local axes; right-multiplied grasp rotation",
            translation_scenario_axes="TCP axes; empirical train error-box corners plus nominal zero offset",
            translation_gain_m=.025, rotation_gain_rad=-.05,
            predictor="Full commanded TCP delta; root-frame intrinsic XYZ rotation and fixed rigid grasp",
            empirical_validation_coverage_reference=130/202,
            empirical_validation_coverage_source="Frozen Step 1 grasp-uncertainty.p6z94edp diagnostic; not fitted here",
            continuous_time_certificate=False, robust_cbf_certificate=False, safety_guarantee=False)

    def _tcp(self, obs):
        # Do not accept a raw frame or inspect hidden state fields.
        return _pose(getattr(obs, "tcp_world_p_qwxyz"), "runtime TCP")

    def _predict_from_grasp(self, tcp, action, fractions, grasp):
        """Match the audited check_f_offline.predict command convention exactly."""
        wheel = _compose(tcp, grasp)
        delta_xyz_root = .1*np.clip(self._root_from_seat.apply(.25*action[:3]), -1., 1.)
        delta_rot_root = self._root_from_seat.apply(action[3:])
        delta_rot_root /= max(1., .5*float(np.linalg.norm(delta_rot_root)))
        delta_rot_root *= -.05
        scaled = Rotation.from_euler("XYZ", fractions[:, None]*delta_rot_root)
        world_delta = self._world_from_root*scaled*self._world_from_root.inv()
        result = np.empty((len(fractions), 7))
        result[:, :3] = (tcp[:3] + fractions[:, None]*self._world_from_root.apply(delta_xyz_root)
                         + world_delta.apply(wheel[:3]-tcp[:3]))
        result[:, 3:] = (world_delta*_rotation(wheel)).as_quat(scalar_first=True)
        return result

    def predict_wheel(self, obs, action, fractions):
        """Return nominal estimated wheel poses for requested command fractions."""
        tcp, action = self._tcp(obs), _action(action)
        fractions = np.asarray(fractions, dtype=float)
        require(fractions.ndim == 1 and len(fractions) and np.isfinite(fractions).all() and
                np.all((fractions >= 0.) & (fractions <= 1.)), "Invalid action sweep fractions")
        return self._predict_from_grasp(tcp, action, fractions, self._grasp)

    def estimated_state(self, obs):
        """Compute estimated alignment only; never read task-success predicates."""
        wheel = _compose(self._tcp(obs), self._grasp)
        relative = _compose(self._fixture_inverse, wheel)
        phi = np.radians(90. + 72.*np.arange(5))
        target = np.c_[.03*np.cos(phi), .03*np.sin(phi), np.full(5, .015)]
        holes = _rotation(relative).apply(target)+relative[:3]
        nearest = np.linalg.norm(holes[:, None]-target[None], axis=-1).argmin(axis=1)
        error = holes-target[nearest]
        return dict(wheel_world_p_qwxyz=wheel.tolist(), wheel_seat_p_qwxyz=relative.tolist(),
            estimated_worst_lateral_mm=float(1000.*np.linalg.norm(error[:, :2], axis=1).max()),
            estimated_orientation_error_deg=float(np.degrees(_rotation(relative).magnitude())),
            estimated_wheel_z_mm=float(1000.*relative[2]),
            estimated_worst_depth_mm=float(1000.*np.abs(error[:, 2]).max()),
            estimated_worst_hole_distance_mm=float(1000.*np.linalg.norm(error, axis=1).max()),
            state_source="Runtime TCP composed with fixed train-reset grasp calibration")

    def _batch_aabb_separation(self, predicted):
        """Use the audited mesh AABB rule before any costly CSG intersections."""
        if "wheel_vertices_mm" not in self.model or "hub_bounds_mm" not in self.model:
            return np.zeros(len(predicted), dtype=bool), False
        world_from_hub_inverse = _rotation(self._hub).inv()
        relative_rotation = world_from_hub_inverse*Rotation.from_quat(predicted[:, 3:], scalar_first=True)
        translation = world_from_hub_inverse.apply(predicted[:, :3]-self._hub[:3])*1000.
        vertices = np.asarray(self.model["wheel_vertices_mm"], dtype=float)
        bounds = np.asarray(self.model["hub_bounds_mm"], dtype=float)
        require(vertices.ndim == 2 and vertices.shape[1] == 3 and len(vertices) and
                np.isfinite(vertices).all() and bounds.shape == (2, 3) and np.isfinite(bounds).all(),
                "Invalid static AABB model")
        transformed = np.einsum("nij,vj->nvi", relative_rotation.as_matrix(), vertices)+translation[:, None]
        gaps = np.maximum(bounds[0]-transformed.max(axis=1), transformed.min(axis=1)-bounds[1])
        return np.any(gaps > 1e-5, axis=1), True

    def screen(self, obs, action6):
        start = perf_counter()
        result = dict(passed=False, status="invalid_input", reason="invalid_runtime_input_or_action",
            max_sampled_overlap_mm3=None, geometry_evaluations=0, csg_evaluations=0,
            aabb_evaluations=0, known_geometry_states=0, unknown_geometry_states=0,
            scenario_count_planned=len(self._scenario_grasps),
            sweep_fraction_count=len(SWEEP_FRACTIONS), sampled_states_planned=self.parameters["sampled_states_planned"],
            scenario_count_evaluated=0, cache_hit=False,
            endpoint_wheel_pose_p_qwxyz=None,
            empirical_validation_coverage_reference=self.parameters["empirical_validation_coverage_reference"],
            finite_scenarios_only=True, safety_guarantee=False)
        try:
            tcp, action = self._tcp(obs), _action(action6)
            key = (tcp.tobytes(), action.tobytes())
            if key in self._cache:
                cached = copy.deepcopy(self._cache[key])
                self._cache.move_to_end(key)
                cached.update(cache_hit=True, cached_geometry_evaluations=cached["geometry_evaluations"],
                    geometry_evaluations=0, csg_evaluations=0, aabb_evaluations=0,
                    screen_wall_ms=1000.*(perf_counter()-start))
                return cached
            fractions = np.asarray(SWEEP_FRACTIONS)
            prediction = np.concatenate([self._predict_from_grasp(tcp, action, fractions, grasp)
                                         for grasp in self._scenario_grasps])
            result["endpoint_wheel_pose_p_qwxyz"] = prediction[len(fractions)-1].tolist()
            separated, aabb_available = self._batch_aabb_separation(prediction)
            result["aabb_evaluations"] = len(prediction) if aabb_available else 0
            result.update(status="clear", reason="all_sampled_estimated_scenarios_clear", passed=True)
            for index, wheel in enumerate(prediction):
                result["geometry_evaluations"] += 1
                result["scenario_count_evaluated"] = index//len(fractions)+1
                if separated[index]:
                    value = 0.
                else:
                    result["csg_evaluations"] += 1
                    try:
                        measured = self.geometry.measure_reference_frame(self.model, wheel, self._hub)
                        value = measured.get(OVERLAP_KEY)
                        valid = measured.get("geometry_valid") is True and value is not None
                        valid = valid and np.isfinite(float(value)) and float(value) >= 0.
                    except Exception as error:
                        measured = {"error": f"{type(error).__name__}: {error}"}
                        valid = False
                    if not valid:
                        result.update(passed=False, status="unknown", reason="unresolved_sampled_geometry",
                            unknown_geometry_states=1, failed_scenario=index//len(fractions),
                            failed_fraction=float(fractions[index % len(fractions)]),
                            geometry_error=str(measured.get("error", "Invalid reference geometry result")))
                        break
                    value = float(value)
                result["known_geometry_states"] += 1
                peak = result["max_sampled_overlap_mm3"]
                result["max_sampled_overlap_mm3"] = value if peak is None else max(peak, value)
                if value > OVERLAP_TOLERANCE_MM3:
                    result.update(passed=False, status="blocked_overlap", reason="sampled_current_or_predicted_overlap",
                        failed_scenario=index//len(fractions),
                        failed_fraction=float(fractions[index % len(fractions)]),
                        failed_wheel_pose_p_qwxyz=wheel.tolist())
                    break
            result["screen_wall_ms"] = 1000.*(perf_counter()-start)
            self._cache[key] = copy.deepcopy(result)
            self._cache.move_to_end(key)
            while len(self._cache) > CACHE_SIZE:
                self._cache.popitem(last=False)
            return result
        except (AttributeError, TypeError, ValueError, KeyError) as error:
            result.update(passed=False, status="invalid_input", reason="invalid_runtime_input_or_static_screen_model",
                          error=f"{type(error).__name__}: {error}", screen_wall_ms=1000.*(perf_counter()-start))
            return result


def build_screen(project, fixture_world_p_qwxyz, calibration_json):
    """Load audited static CAD and fixed robot-base calibration without simulation."""
    project = Path(project).resolve()
    source = project/"scripts/diagnostics/insertion_safety/validated/reference_geometry.py"
    require(source.is_file() and _sha(source) == GEOMETRY_SHA256, "Audited reference geometry source differs")
    module_name = "_kinova_step3_reference_geometry_" + GEOMETRY_SHA256[:16]
    spec = importlib.util.spec_from_file_location(module_name, source)
    require(spec is not None and spec.loader is not None, "Cannot load audited reference geometry")
    geometry = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = geometry
    spec.loader.exec_module(geometry)
    model = geometry.build_reference_model(project)
    reference = project/"runs"/REFERENCE_EVALUATION
    config = json.loads((reference/"run_config.json").read_text(encoding="ascii"))
    require(config["checkpoint_sha256"] == CHECKPOINT_SHA256, "Static reference PPO checkpoint differs")
    summary_path = reference/"evaluation_summary.json"
    summary = json.loads(summary_path.read_text(encoding="ascii"))
    root = summary["episodes"][0]["reset_robot_state"]["robot_pose_p_qwxyz"]
    root = _pose(root, "fixed reference robot root")
    provenance = dict(reference_geometry_source_sha256=GEOMETRY_SHA256,
        robot_root_calibration_source=str(summary_path), robot_root_calibration_sha256=_sha(summary_path),
        wheel_asset_sha256=model["validation"]["wheel_source_sha256"],
        hub_asset_sha256=model["validation"]["hub_source_sha256"],
        robot_root_assumption="Fixed robot base from the audited reference reset; no runtime root pose is read",
        hub_pose_source="Known fixture pose composed with inverse fixed CAD seat-in-hub transform")
    return GeometryScreen(geometry, model, fixture_world_p_qwxyz, calibration_json, root, provenance)
