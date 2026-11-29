"""Check failure cleanup and exit reporting without ROS or a simulator."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


SOURCE = Path(__file__).resolve().parents[1] / "ros_gripper_loop.py"
SPEC = importlib.util.spec_from_file_location("gripper_ros_lifecycle", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class RosLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.mesh = self.directory / "mesh.stl"
        self.mesh.write_text("fixture")
        self.args = SimpleNamespace(
            sim_python=Path(sys.executable), project_dir=self.directory,
            output_dir=self.directory / "run", checkpoint=None,
            checkpoint_manifest=None, controller="zero", max_steps=2,
            seed=0, num_episodes=1, timeout=2, replay=None,
            start_paused=False, pause_on_hub_contact=False,
            exit_on_complete=True, loop=False, hz=10,
        )

    def ros_modules(self, *, node_failure=None):
        class FakeNode:
            def __init__(self, *args, **kwargs):
                if node_failure is not None:
                    raise node_failure
                self.publish = Mock()
                self.destroy_node = Mock()
                self.create_publisher = Mock()
                self.create_service = Mock()
                self.create_timer = Mock()
                self.get_logger = Mock(return_value=Mock())

        class Shutdown(Exception):
            pass

        exports = {
            "rclpy": {
                "init": Mock(), "ok": Mock(return_value=True),
                "shutdown": Mock(), "spin_once": lambda node, **kwargs: node.tick(),
            },
            "rclpy.node": {"Node": FakeNode},
            "rclpy.executors": {"ExternalShutdownException": Shutdown},
            "rclpy.qos": {
                "QoSProfile": Mock(),
                "ReliabilityPolicy": SimpleNamespace(RELIABLE=1),
                "DurabilityPolicy": SimpleNamespace(TRANSIENT_LOCAL=1),
            },
            "geometry_msgs.msg": {"TransformStamped": object},
            "sensor_msgs.msg": {"JointState": object},
            "std_msgs.msg": {"String": object},
            "std_srvs.srv": {"SetBool": object, "Trigger": object},
            "tf2_ros": {"TransformBroadcaster": Mock()},
            "visualization_msgs.msg": {"Marker": object, "MarkerArray": object},
        }
        modules = {}
        for name, attributes in exports.items():
            module = ModuleType(name)
            module.__dict__.update(attributes)
            modules[name] = module
        return modules

    def worker(self):
        metadata = {key: str(self.mesh) for key in
                    ("robot_urdf", "wheel_mesh", "hub_mesh", "leg_mesh")}
        metadata["controller"] = "zero"
        return Mock(metadata=metadata)

    def run_main(self, worker, modules):
        with patch.dict(sys.modules, modules), patch.object(
            MODULE, "parse_args", return_value=self.args
        ), patch.object(MODULE, "Worker", return_value=worker), patch("builtins.print"):
            MODULE.main()

    def test_process_start_failure_closes_open_log(self):
        opened = []
        real_open = Path.open

        def track_open(path, *args, **kwargs):
            stream = real_open(path, *args, **kwargs)
            opened.append(stream)
            return stream

        with patch.object(Path, "open", track_open), patch.object(
            MODULE.subprocess, "Popen", side_effect=FileNotFoundError("missing interpreter")
        ):
            with self.assertRaisesRegex(FileNotFoundError, "missing interpreter"):
                MODULE.Worker(self.args)
        self.assertEqual(len(opened), 1)
        self.assertTrue(opened[0].closed)

    def test_graceful_close_preserves_status_and_closes_resources(self):
        child = self.directory / "fake_worker.py"
        marker = self.directory / "close_status.txt"
        child.write_text(
            "import json, pathlib, sys\n"
            "print('GRIPPER_RPC ' + json.dumps({'ok': True, 'event': 'ready', 'metadata': {}}), flush=True)\n"
            "for line in sys.stdin:\n"
            "    request = json.loads(line)\n"
            "    if request['op'] == 'close':\n"
            "        pathlib.Path(sys.argv[1]).write_text(request['status'])\n"
            "        break\n"
        )
        real_popen = subprocess.Popen

        def start_fixture(command, **kwargs):
            return real_popen([sys.executable, str(child), str(marker)], **kwargs)

        with patch.object(MODULE.subprocess, "Popen", side_effect=start_fixture):
            worker = MODULE.Worker(self.args)
            worker.close("complete")
            worker.close("interrupted")
        self.assertEqual(marker.read_text(), "complete")
        self.assertEqual(worker.process.returncode, 0)
        self.assertTrue(worker.process.stdin.closed)
        self.assertTrue(worker.process.stdout.closed)
        self.assertTrue(worker.log.closed)

    def test_missing_asset_finalizes_worker_before_ros_initialization(self):
        worker = self.worker()
        worker.metadata["hub_mesh"] = str(self.directory / "missing.stl")
        modules = self.ros_modules()
        with self.assertRaisesRegex(FileNotFoundError, "RViz asset unavailable"):
            self.run_main(worker, modules)
        worker.close.assert_called_once_with("error")
        modules["rclpy"].init.assert_not_called()

    def test_ros_initialization_failure_finalizes_worker(self):
        worker = self.worker()
        modules = self.ros_modules()
        modules["rclpy"].init.side_effect = RuntimeError("ROS init failed")
        with self.assertRaisesRegex(RuntimeError, "ROS init failed"):
            self.run_main(worker, modules)
        worker.close.assert_called_once_with("error")

    def test_node_constructor_failure_finalizes_worker_as_error(self):
        worker = self.worker()
        modules = self.ros_modules(node_failure=RuntimeError("node init failed"))
        with self.assertRaisesRegex(RuntimeError, "node init failed"):
            self.run_main(worker, modules)
        worker.close.assert_called_once_with("error")
        modules["rclpy"].shutdown.assert_called_once_with()

    def test_step_failure_is_reported_after_cleanup(self):
        worker = self.worker()
        worker.call.side_effect = [{"done": False}, RuntimeError("step failed")]
        modules = self.ros_modules()
        with self.assertRaisesRegex(RuntimeError, "ROS gripper loop failed") as caught:
            self.run_main(worker, modules)
        self.assertEqual(str(caught.exception.__cause__), "step failed")
        worker.close.assert_called_once_with("error")
        modules["rclpy"].shutdown.assert_called_once_with()

    def test_completed_batch_keeps_successful_exit_and_complete_status(self):
        worker = self.worker()
        worker.call.side_effect = [{"done": False}, {"done": True}]
        modules = self.ros_modules()
        self.run_main(worker, modules)
        self.assertEqual(worker.call.call_count, 2)
        worker.close.assert_called_once_with("complete")
        modules["rclpy"].shutdown.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
