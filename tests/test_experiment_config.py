"""Check profile isolation without importing the CUDA-backed package."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
from pathlib import Path
import unittest


MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "kinova_wheel" / "experiment_config.py"
)
SPEC = importlib.util.spec_from_file_location("experiment_config_under_test", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
CONFIG = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONFIG)


def make_environment_shell():
    """Execute the real constructor/metadata methods with a CPU-only BaseEnv.

    The stub records effective parameters when BaseEnv would first build/reset
    the scene. It makes constructor ordering and instance isolation testable
    without importing the environment's simulator dependencies.
    """
    path = MODULE_PATH.parent / "envs" / "wheel_mount_fixed.py"
    source = ast.parse(path.read_text())
    environment = next(
        node for node in source.body
        if isinstance(node, ast.ClassDef) and node.name == "KinovaWheelMountFixedEnv"
    )
    methods = [
        node for node in environment.body
        if isinstance(node, ast.FunctionDef) and node.name in {"__init__", "experiment_config"}
    ]
    shell = ast.ClassDef(
        name="EnvironmentShell", bases=[ast.Name(id="BaseEnv", ctx=ast.Load())],
        keywords=[], body=methods, decorator_list=[],
    )
    module = ast.fix_missing_locations(ast.Module(body=[shell], type_ignores=[]))

    class BaseEnv:
        _start_backoff = 0.07
        _mount_xy_range = 0.10
        _mount_yaw_range = math.radians(15)
        _percept_xy_bias = 0.002
        _percept_yaw_bias = math.radians(1)
        _percept_clock_bias = math.radians(1)
        _action_scale = 0.1
        _obs_horizon = 16
        _residual_horizon = 8
        critic_extra_dim = 9
        _ik_iterations = 20

        def __init__(self, *args, **kwargs):
            self.settings_at_base_init = self.experiment_config
            self.base_kwargs = kwargs

    namespace = {"BaseEnv": BaseEnv, "resolve_profile": CONFIG.resolve_profile}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace["EnvironmentShell"]


class ExperimentProfileTests(unittest.TestCase):
    def test_legacy_does_not_override_existing_or_process_local_parameters(self):
        inherited = {
            "_mount_xy_range": 0.10,
            "_mount_yaw_range": math.radians(15),
            "_percept_xy_bias": 0.002,
            "_percept_yaw_bias": math.radians(1),
            "_percept_clock_bias": math.radians(1),
        }
        for base in (inherited, dict.fromkeys(inherited, 0.0)):
            resolved = {**base, **CONFIG.resolve_profile("legacy")}
            self.assertEqual(resolved, base)
        self.assertEqual(CONFIG.resolve_profile("legacy"), {})

    def test_nominal_removes_randomization_and_bias_only(self):
        parameters = CONFIG.resolve_profile("nominal")
        self.assertEqual(
            set(parameters),
            {
                "_mount_xy_range", "_mount_yaw_range", "_percept_xy_bias",
                "_percept_yaw_bias", "_percept_clock_bias",
            },
        )
        self.assertTrue(all(value == 0.0 for value in parameters.values()))

    def test_small_uses_world_xy_meters_and_yaw_radians_without_bias(self):
        parameters = CONFIG.resolve_profile("small")
        self.assertEqual(parameters["_mount_xy_range"], 0.005)
        self.assertAlmostEqual(parameters["_mount_yaw_range"], math.radians(2))
        for field in ("_percept_xy_bias", "_percept_yaw_bias", "_percept_clock_bias"):
            self.assertEqual(parameters[field], 0.0)
        self.assertTrue(all(math.isfinite(value) and value >= 0 for value in parameters.values()))

    def test_resolved_profiles_do_not_share_mutable_state(self):
        first = CONFIG.resolve_profile("small")
        first["_mount_xy_range"] = 42.0
        first["_start_backoff"] = 99.0
        self.assertEqual(CONFIG.resolve_profile("small")["_mount_xy_range"], 0.005)
        self.assertNotIn("_start_backoff", CONFIG.resolve_profile("small"))
        self.assertEqual(CONFIG.resolve_profile("legacy"), {})
        self.assertEqual(CONFIG.resolve_profile("nominal")["_mount_xy_range"], 0.0)

    def test_unknown_and_mistyped_profiles_fail_explicitly(self):
        for value in ("", "Legacy", "nomimal", "small "):
            with self.subTest(value=value), self.assertRaises(ValueError):
                CONFIG.resolve_profile(value)
        for value in (None, 0, True, [], {}):
            with self.subTest(value=value), self.assertRaises(TypeError):
                CONFIG.resolve_profile(value)


class EnvironmentProfileApplicationTests(unittest.TestCase):
    def test_legacy_preserves_class_overrides_and_default_controller(self):
        environment = make_environment_shell()
        environment._mount_xy_range = 0.0
        environment._percept_xy_bias = 0.0
        instance = environment()
        self.assertNotIn("_mount_xy_range", instance.__dict__)
        self.assertEqual(instance.settings_at_base_init["mount_xy_range_m"], 0.0)
        self.assertEqual(instance.experiment_config["percept_xy_bias_m"], 0.0)
        self.assertEqual(instance.base_kwargs["control_mode"], "pd_ee_delta_pose")

    def test_profiles_apply_before_base_reset_without_mutating_other_instances(self):
        environment = make_environment_shell()
        small = environment(experiment_profile="small", diagnostic_cameras=True)
        nominal = environment(experiment_profile="nominal")
        legacy = environment()
        self.assertEqual(small.settings_at_base_init["mount_xy_range_m"], 0.005)
        self.assertEqual(nominal.settings_at_base_init["mount_xy_range_m"], 0.0)
        self.assertEqual(legacy.settings_at_base_init["mount_xy_range_m"], 0.10)
        self.assertEqual(environment._mount_xy_range, 0.10)
        self.assertEqual(small.settings_at_base_init["diagnostic_cameras"], True)
        for instance in (small, nominal, legacy):
            self.assertEqual(instance.experiment_config["start_backoff_m"], 0.07)
            self.assertEqual(instance.experiment_config["action_scale"], 0.1)
            self.assertEqual(instance.experiment_config["obs_horizon"], 16)

    def test_effective_metadata_is_json_serializable_and_not_shared(self):
        instance = make_environment_shell()(experiment_profile="nominal")
        first = instance.experiment_config
        encoded = json.loads(json.dumps(first, allow_nan=False))
        self.assertEqual(encoded, first)
        first["action_scale"] = 42.0
        self.assertEqual(instance.experiment_config["action_scale"], 0.1)
        instance._action_scale = 0.2
        self.assertEqual(instance.experiment_config["action_scale"], 0.2)

    def test_invalid_camera_flag_fails_before_base_initialization(self):
        environment = make_environment_shell()
        for value in ("false", 0, 1, None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                environment(diagnostic_cameras=value)


if __name__ == "__main__":
    unittest.main()
