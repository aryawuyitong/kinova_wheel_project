"""Check command fidelity, saved replay, and worker finalization without ROS."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


SOURCE = Path(__file__).resolve().parents[1] / "scripts/diagnostics/ros_policy_loop.py"
SPEC = importlib.util.spec_from_file_location("diagnostic_ros_loop", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class RosDiagnosticHelpersTest(unittest.TestCase):
    def args(self, directory):
        return SimpleNamespace(
            sim_python=Path(sys.executable), project_dir=directory,
            checkpoint=None, output_dir=directory / "run", seed=2,
            num_episodes=1, max_steps=10, action_mode="deterministic",
            controller="zero", experiment_profile="nominal", baseline_pair="seed2",
            record_video=True, diagnostic_cameras=True, stop_at_force_N=None,
            timeout=5, probe_detailed_contacts=True,
        )

    def test_zero_command_omits_checkpoint_and_retains_diagnostic_settings(self):
        args = self.args(Path("/simulation"))
        command = MODULE.worker_command(args)
        self.assertNotIn("--checkpoint", command)
        for flag, value in [("--controller", "zero"), ("--experiment-profile", "nominal"),
                            ("--seed", "2"), ("--max-steps", "10"),
                            ("--baseline-pair", "seed2")]:
            self.assertEqual(command[command.index(flag) + 1], value)
        self.assertIn("--diagnostic-cameras", command)
        self.assertIn("--probe-detailed-contacts", command)

    def test_parse_rejects_nonfinite_rate_timeout_and_force(self):
        with tempfile.TemporaryDirectory() as temporary:
            replay = Path(temporary) / "rollout.jsonl"
            replay.write_text("")
            for flag in ["--hz", "--timeout", "--stop-at-force-N"]:
                for value in ["nan", "inf", "-inf"]:
                    with self.subTest(flag=flag, value=value), patch("sys.stderr"):
                        with self.assertRaises(SystemExit) as caught:
                            MODULE.parse_args(["--replay", str(replay), f"{flag}={value}"])
                        self.assertEqual(caught.exception.code, 2)

    def test_policy_command_retains_selected_checkpoint_and_force_stop(self):
        args = self.args(Path("/simulation"))
        args.controller, args.checkpoint = "policy", Path("/simulation/model.pt")
        args.stop_at_force_N = 100.0
        command = MODULE.worker_command(args)
        self.assertEqual(command[command.index("--checkpoint") + 1], str(args.checkpoint))
        self.assertEqual(command[command.index("--stop-at-force-N") + 1], "100.0")

    def test_replay_selects_episode_without_manufacturing_reset_force(self):
        records = [
            {"event": "metadata", "baseline_pair": "same-start"},
            {"event": "frame", "episode": 0, "step": 0, "contact_force_N": None},
            {"event": "frame", "episode": 1, "step": 0, "contact_force_N": None},
            {"event": "frame", "episode": 1, "step": 1, "contact_force_N": 12.0},
            {"event": "session_closed", "status": "complete"},
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rollout.jsonl"
            path.write_text("\n".join(json.dumps(record) for record in records))
            metadata, frames = MODULE.load_replay(path, 1)
        self.assertEqual(metadata["baseline_pair"], "same-start")
        self.assertEqual([frame["step"] for frame in frames], [0, 1])
        self.assertIsNone(frames[0]["contact_force_N"])
        self.assertEqual(frames[1]["contact_force_N"], 12.0)

    def test_worker_requests_complete_shutdown_and_closes_resources(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            child = directory / "fake_worker.py"
            marker = directory / "shutdown_status.txt"
            child.write_text(
                "import json, pathlib, sys\n"
                "print('KINOVA_RPC ' + json.dumps({'ok': True, 'event': 'ready', 'metadata': {}}), flush=True)\n"
                "for line in sys.stdin:\n"
                "    request = json.loads(line)\n"
                "    if request['op'] == 'close':\n"
                "        pathlib.Path(sys.argv[1]).write_text(request['status'])\n"
                "        break\n"
                "    print('KINOVA_RPC ' + json.dumps({'ok': True, 'result': request['op']}), flush=True)\n"
            )
            args = self.args(directory)
            with patch.object(MODULE, "worker_command", return_value=[sys.executable, "-u", str(child), str(marker)]):
                worker = MODULE.Worker(args)
                # Control+C must reach the ROS parent, which finalizes the worker
                # through RPC instead of racing a child KeyboardInterrupt.
                self.assertNotEqual(os.getsid(worker.process.pid), os.getsid(0))
                self.assertEqual(worker.call("step"), "step")
                worker.close(status="complete")
                worker.close(status="interrupted")
            self.assertEqual(marker.read_text(), "complete")
            self.assertEqual(worker.process.returncode, 0)
            self.assertTrue(worker.log.closed)
            self.assertTrue(worker.process.stdin.closed)
            self.assertTrue(worker.process.stdout.closed)
            self.assertFalse(worker.reader.is_alive())

    def test_worker_start_failure_closes_log(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.args(Path(temporary))
            opened = []
            real_open = Path.open

            def track_open(path, *positional, **keywords):
                stream = real_open(path, *positional, **keywords)
                opened.append(stream)
                return stream

            with patch.object(Path, "open", track_open), patch.object(
                MODULE.subprocess, "Popen", side_effect=FileNotFoundError("missing interpreter")
            ):
                with self.assertRaises(FileNotFoundError):
                    MODULE.Worker(args)
            self.assertEqual(len(opened), 1)
            self.assertTrue(opened[0].closed)

    def test_node_constructor_failure_finalizes_worker_as_error(self):
        class FailingNode:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("node construction failed")

        class Shutdown(Exception):
            pass

        modules = {}
        exports = {
            "rclpy": {"init": Mock(), "ok": Mock(return_value=True), "shutdown": Mock()},
            "rclpy.node": {"Node": FailingNode},
            "rclpy.executors": {"ExternalShutdownException": Shutdown},
            "rclpy.qos": {"QoSProfile": object, "ReliabilityPolicy": object, "DurabilityPolicy": object},
            "geometry_msgs.msg": {"Point": object, "TransformStamped": object},
            "sensor_msgs.msg": {"JointState": object},
            "std_msgs.msg": {"String": object},
            "std_srvs.srv": {"SetBool": object, "Trigger": object},
            "tf2_ros": {"TransformBroadcaster": object},
            "visualization_msgs.msg": {"Marker": object, "MarkerArray": object},
        }
        for name, attributes in exports.items():
            module = ModuleType(name)
            module.__dict__.update(attributes)
            modules[name] = module
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            mesh = directory / "mesh.stl"
            mesh.write_text("test")
            worker = Mock(metadata={name: str(mesh) for name in ["wheel_mesh", "hub_mesh", "leg_mesh"]})
            args = self.args(directory)
            args.replay = None
            with patch.dict(sys.modules, modules), patch.object(MODULE, "parse_args", return_value=args), patch.object(
                MODULE, "Worker", return_value=worker
            ), patch("builtins.print"):
                with self.assertRaisesRegex(RuntimeError, "node construction failed"):
                    MODULE.main()
        worker.close.assert_called_once_with(status="error")
        modules["rclpy"].shutdown.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
