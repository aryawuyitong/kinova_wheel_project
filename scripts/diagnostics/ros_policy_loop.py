"""ROS 2 controls each inference/physics step in a separate ManiSkill Python.

Also supports saved JSONL replay. Robot commands are never published.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path


def worker_command(args):
    """Build the simulation command without importing ROS or simulation packages."""
    command = [str(args.sim_python), "-u", str(Path(__file__).with_name("sim_worker.py")),
               "--rpc", "--project-dir", str(args.project_dir),
               "--output-dir", str(args.output_dir), "--seed", str(args.seed),
               "--num-episodes", str(args.num_episodes), "--max-steps", str(args.max_steps),
               "--action-mode", args.action_mode, "--controller", args.controller,
               "--experiment-profile", args.experiment_profile,
               "--baseline-pair", args.baseline_pair]
    if args.checkpoint is not None:
        command += ["--checkpoint", str(args.checkpoint)]
    if args.record_video:
        command += ["--record-video"]
    if args.diagnostic_cameras:
        command += ["--diagnostic-cameras"]
    if args.probe_detailed_contacts:
        command += ["--probe-detailed-contacts"]
    if args.stop_at_force_N is not None:
        command += ["--stop-at-force-N", str(args.stop_at_force_N)]
    return command


def load_replay(path, episode):
    """Return an unmodified recorded episode; never advance simulation in replay."""
    metadata, frames = None, []
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid replay JSON at line {line_number}: {exc}") from exc
            if record.get("event") == "metadata":
                metadata = record
            elif record.get("event") == "frame" and record.get("episode") == episode:
                frames.append(record)
    if metadata is None or not frames:
        raise ValueError("No metadata or frames for the selected episode")
    return metadata, frames


class Worker:
    def __init__(self, args):
        self.timeout = args.timeout
        self.process = None
        self.reader = None
        self.closed = False
        self.log = args.output_dir.with_suffix(".worker.log").open("x", buffering=1)
        child_environment = os.environ.copy()
        # ROS Humble's Python 3.10 extension paths must not enter the simulation
        # interpreter. Its own editable installs supply ManiSkill dependencies.
        child_environment.pop("PYTHONPATH", None)
        child_environment.pop("PYTHONHOME", None)
        self.responses = queue.Queue()
        try:
            self.process = subprocess.Popen(worker_command(args), stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=self.log,
                                            text=True, bufsize=1, env=child_environment,
                                            start_new_session=True)
            self.reader = threading.Thread(target=self.read, daemon=True)
            self.reader.start()
            ready = self.receive()
            if ready.get("event") != "ready":
                raise RuntimeError(f"Unexpected worker startup response: {ready}")
            self.metadata = ready["metadata"]
        except BaseException:
            self.close(status="error")
            raise

    def read(self):
        try:
            for line in self.process.stdout:
                if line.startswith("KINOVA_RPC "):
                    try:
                        self.responses.put(json.loads(line[len("KINOVA_RPC "):]))
                    except Exception as exc:
                        self.responses.put({"ok": False, "error": str(exc)})
                else:
                    self.log.write(line)
        finally:
            self.responses.put({"ok": False, "error": "Worker stdout closed; inspect .worker.log"})

    def receive(self):
        try:
            response = self.responses.get(timeout=self.timeout)
        except queue.Empty:
            raise TimeoutError("ManiSkill worker timed out; inspect .worker.log")
        if not response.get("ok"):
            raise RuntimeError(response.get("error", "Worker error"))
        return response

    def call(self, op, **kwargs):
        self.process.stdin.write(json.dumps({"op": op, **kwargs}) + "\n")
        self.process.stdin.flush()
        return self.receive()["result"]

    def close(self, status="interrupted"):
        if self.closed:
            return
        self.closed = True
        if self.process is not None and self.process.poll() is None:
            try:
                # A bounded graceful close lets RecordEpisode finalize the video.
                self.process.stdin.write(json.dumps({"op": "close", "status": status}) + "\n")
                self.process.stdin.flush()
                self.process.wait(timeout=15)
            except Exception:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        if self.reader is not None:
            self.reader.join(timeout=2)
        if self.process is not None:
            for stream in (self.process.stdin, self.process.stdout):
                if stream is not None:
                    stream.close()
        self.log.close()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim-python", type=Path)
    p.add_argument("--project-dir", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-episodes", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--hz", type=float, default=10)
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--action-mode", choices=["deterministic", "sampled"], default="deterministic")
    p.add_argument("--controller", choices=["policy", "zero"], default="policy")
    p.add_argument("--experiment-profile", choices=["legacy", "nominal", "small"], default="legacy")
    p.add_argument("--baseline-pair", default="", help="Shared label for explicitly paired policy/zero runs")
    p.add_argument("--diagnostic-cameras", action="store_true")
    p.add_argument("--probe-detailed-contacts", action="store_true",
                   help="Probe simulator support for detailed contact records; never infer labels from net force")
    p.add_argument("--record-video", action="store_true")
    p.add_argument("--start-paused", action="store_true")
    p.add_argument("--pause-on-contact", action="store_true")
    p.add_argument("--stop-at-force-N", type=float)
    p.add_argument("--replay", type=Path)
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--loop", action="store_true")
    p.add_argument("--exit-on-complete", action="store_true",
                   help="Finalize recordings and exit after the finite batch or replay")
    a = p.parse_args(argv)
    if (not math.isfinite(a.hz) or not math.isfinite(a.timeout) or
            a.hz <= 0 or a.timeout <= 0 or a.num_episodes < 1 or not 1 <= a.max_steps <= 200):
        p.error("Invalid rate, episode count, timeout or horizon")
    if a.loop and a.exit_on_complete:
        p.error("--loop and --exit-on-complete are mutually exclusive")
    if a.stop_at_force_N is not None and (not math.isfinite(a.stop_at_force_N) or a.stop_at_force_N <= 0):
        p.error("--stop-at-force-N must be finite and positive")
    if a.replay:
        if not a.replay.is_file():
            p.error("Replay file not found")
    else:
        required = ["sim_python", "project_dir", "output_dir"]
        if a.controller == "policy":
            required.append("checkpoint")
        for name in required:
            if getattr(a, name) is None:
                p.error(f"Live mode requires --{name.replace('_', '-')}")
        for name in ["sim_python"] + (["checkpoint"] if a.checkpoint is not None else []):
            if not getattr(a, name).is_file():
                p.error(f"Not a file: {getattr(a, name)}")
        if a.output_dir.exists():
            p.error("Output already exists; use a new name")
        if not a.project_dir.is_dir():
            p.error("Project directory not found")
        a.output_dir.parent.mkdir(parents=True, exist_ok=True)
    return a


def main():
    a = parse_args()
    import rclpy
    from rclpy.node import Node
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from geometry_msgs.msg import Point, TransformStamped
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from std_srvs.srv import SetBool, Trigger
    from tf2_ros import TransformBroadcaster
    from visualization_msgs.msg import Marker, MarkerArray

    worker = None
    worker_status = "error"
    try:
        if a.replay:
            metadata, frames = load_replay(a.replay, a.episode)
        else:
            print("Starting ManiSkill worker; first initialization can take time. See .worker.log.", flush=True)
            worker = Worker(a)
            metadata = worker.metadata
            frames = None
        for name in ["wheel_mesh", "hub_mesh", "leg_mesh"]:
            if not Path(metadata[name]).is_file():
                raise FileNotFoundError(f"RViz must access this server-side asset: {metadata[name]}")

        class PolicyLoop(Node):
            def __init__(self):
                super().__init__("kinova_policy_inference")
                self.paused = a.start_paused
                self.batch_complete = False
                self.should_exit = False
                self.execution_error = None
                self.contact_paused = False
                self.index = 0
                self.episode = 0
                self.previous_step = -1
                self.latest = frames[0] if frames else worker.call("reset", seed=a.seed, episode=0)
                qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                 durability=DurabilityPolicy.TRANSIENT_LOCAL)
                self.scene_pub = self.create_publisher(MarkerArray, "/kinova_repro/scene", qos)
                self.state_pub = self.create_publisher(JointState, "/joint_states", 10)
                self.status_pub = self.create_publisher(String, "/kinova_repro/status", qos)
                self.tf_pub = TransformBroadcaster(self)
                self.create_service(SetBool, "/kinova_repro/set_paused", self.pause_service)
                self.create_service(Trigger, "/kinova_repro/step", self.step_service)
                self.create_timer(1 / a.hz, self.tick)
                self.publish()
                self.get_logger().info(
                    f"READY mode={'REPLAY' if a.replay else 'LIVE_ROS_STEPPED'} paused={self.paused} "
                    f"profile={metadata.get('experiment_profile', 'legacy')} "
                    f"baseline_pair={metadata.get('baseline_pair', '')}")

            def pause_service(self, req, response):
                self.paused = req.data
                response.success = True
                response.message = f"paused={self.paused}"
                return response

            def step_service(self, req, response):
                if not self.paused:
                    response.success = False
                    response.message = "Pause first before requesting one step"
                    return response
                try:
                    self.advance()
                    self.publish()
                    response.success = not self.batch_complete
                    response.message = f"seed={self.latest['seed']} step={self.latest['step']} complete={self.batch_complete}"
                except Exception as exc:
                    response.success = False
                    response.message = str(exc)
                    self.paused = True
                return response

            def advance(self):
                if self.batch_complete:
                    return
                if frames:
                    self.index += 1
                    if self.index >= len(frames):
                        if not a.loop:
                            self.complete()
                            return
                        self.index = 0
                        self.contact_paused = False
                    self.latest = frames[self.index]
                else:
                    if self.latest["done"]:
                        self.episode += 1
                        if self.episode >= a.num_episodes:
                            self.complete()
                            return
                        self.contact_paused = False
                        self.latest = worker.call("reset", seed=a.seed + self.episode, episode=self.episode)
                    else:
                        self.latest = worker.call("step")
                force = self.latest["contact_force_N"]
                if (a.pause_on_contact and not self.contact_paused and force is not None
                        and force > metadata.get("contact_epsilon_N", 0.01)):
                    self.paused = self.contact_paused = True
                    self.get_logger().info("CONTACT: paused after this physics step; inspect, single-step, or resume.")

            def complete(self):
                self.batch_complete = self.paused = True
                self.should_exit = a.exit_on_complete
                message = ("BATCH COMPLETE. Finalizing recordings and exiting."
                           if a.exit_on_complete else
                           "BATCH COMPLETE. Display stays open; Control+C closes it. Results remain complete.")
                self.get_logger().info(message)

            def tick(self):
                try:
                    if not self.paused:
                        self.advance()
                    # Re-stamp paused poses so TF remains available while inspecting.
                    self.publish()
                except Exception as exc:
                    self.paused = True
                    self.get_logger().error(f"Execution paused on error: {exc}; inspect worker log")
                    self.execution_error = exc
                    if a.exit_on_complete:
                        self.should_exit = True

            def publish(self):
                f = self.latest
                stamp = self.get_clock().now().to_msg()
                joint = JointState()
                joint.header.stamp = stamp
                joint.name = metadata["joint_names"]
                joint.position = f["joint_positions"]
                self.state_pub.publish(joint)
                pose = f["robot_pose_p_qwxyz"]
                tf = TransformStamped()
                tf.header.stamp = stamp
                tf.header.frame_id, tf.child_frame_id = "world", "base_link"
                tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = pose[:3]
                tf.transform.rotation.w, tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z = pose[3:]
                self.tf_pub.sendTransform(tf)
                # These are measured or recorded poses, not estimated contact locations.
                for pose_key, frame_id in [
                    ("wheel_pose_p_qwxyz", "kinova_wheel"),
                    ("true_seated_pose_p_qwxyz", "kinova_true_seated"),
                    ("percept_pose_p_qwxyz", "kinova_perceived_seated"),
                ]:
                    if pose_key not in f:
                        continue
                    pose = f[pose_key]
                    frame = TransformStamped()
                    frame.header.stamp = stamp
                    frame.header.frame_id, frame.child_frame_id = "world", frame_id
                    frame.transform.translation.x, frame.transform.translation.y, frame.transform.translation.z = pose[:3]
                    frame.transform.rotation.w, frame.transform.rotation.x, frame.transform.rotation.y, frame.transform.rotation.z = pose[3:]
                    self.tf_pub.sendTransform(frame)
                scene = MarkerArray()
                for i, (key, posekey, color) in enumerate([
                    ("wheel_mesh", "wheel_pose_p_qwxyz", (0.2, 0.45, 1.0)),
                    ("hub_mesh", "mount_pose_p_qwxyz", (0.0, 0.85, 0.8)),
                    ("leg_mesh", "mount_pose_p_qwxyz", (0.55, 0.55, 0.6)),
                ]):
                    m = Marker()
                    m.header.frame_id, m.header.stamp = "world", stamp
                    m.ns, m.id, m.type, m.action = "assembly", i, Marker.MESH_RESOURCE, Marker.ADD
                    pose = f[posekey]
                    m.pose.position.x, m.pose.position.y, m.pose.position.z = pose[:3]
                    m.pose.orientation.w, m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z = pose[3:]
                    m.mesh_resource = Path(metadata[key]).resolve().as_uri()
                    m.mesh_use_embedded_materials = False
                    m.scale.x = m.scale.y = m.scale.z = 0.001
                    m.color.r, m.color.g, m.color.b = color
                    m.color.a = 1.0
                    scene.markers.append(m)
                for target_index, (pose_key, namespace) in enumerate([
                    ("true_seated_pose_p_qwxyz", "true_seated_axes"),
                    ("percept_pose_p_qwxyz", "perceived_seated_axes"),
                    ("wheel_pose_p_qwxyz", "wheel_axes"),
                ]):
                    if pose_key not in f:
                        continue
                    pose = f[pose_key]
                    for axis_index, axis_color in enumerate([(1.0, 0.0, 0.0),
                                                              (0.0, 1.0, 0.0),
                                                              (0.0, 0.4, 1.0)]):
                        axis = Marker()
                        axis.header.frame_id, axis.header.stamp = "world", stamp
                        axis.ns, axis.id = namespace, axis_index
                        axis.type, axis.action = Marker.ARROW, Marker.ADD
                        axis.pose.position.x, axis.pose.position.y, axis.pose.position.z = pose[:3]
                        axis.pose.orientation.w, axis.pose.orientation.x, axis.pose.orientation.y, axis.pose.orientation.z = pose[3:]
                        end = Point()
                        setattr(end, ["x", "y", "z"][axis_index], 0.035)
                        axis.points = [Point(), end]
                        axis.scale.x, axis.scale.y, axis.scale.z = 0.0015, 0.003, 0.006
                        axis.color.r, axis.color.g, axis.color.b = axis_color
                        axis.color.a = 0.55 if target_index == 1 else 1.0
                        scene.markers.append(axis)
                force = f["contact_force_N"]
                text = Marker()
                text.header.frame_id, text.header.stamp = "world", stamp
                text.ns, text.id, text.type, text.action = "diagnostics", 10, Marker.TEXT_VIEW_FACING, Marker.ADD
                text.pose.position.x, text.pose.position.y = f["mount_pose_p_qwxyz"][:2]
                text.pose.position.z = 0.35
                text.pose.orientation.w = 1.0
                text.scale.z = 0.014
                text.color.r = text.color.g = text.color.b = text.color.a = 1.0
                measured = "unmeasured at reset" if force is None else f"{force:.2f} N"
                mode = "REPLAY" if a.replay else "LIVE ROS"
                text.text = (f"{mode} seed={f['seed']} step={f['step']} paused={self.paused}\n"
                             f"wheel vs hub+leg: {measured}; contact surface unknown")
                scene.markers.append(text)
                self.scene_pub.publish(scene)
                status = String()
                status.data = json.dumps({"mode": mode, "paused": self.paused,
                                          "batch_complete": self.batch_complete,
                                          "baseline_pair": metadata.get("baseline_pair", ""),
                                          "experiment_profile": metadata.get("experiment_profile", "legacy"),
                                          **f})
                self.status_pub.publish(status)
                if self.previous_step != (f["episode"], f["step"]):
                    if f["step"] % 20 == 0 or (force is not None and force > 0.01) or f.get("done"):
                        self.get_logger().info(f"seed={f['seed']} step={f['step']} force={measured} success={f['success']}")
                    self.previous_step = (f["episode"], f["step"])

        rclpy.init()
        node = None
        try:
            node = PolicyLoop()
            while rclpy.ok() and not node.should_exit:
                rclpy.spin_once(node, timeout_sec=0.5)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        finally:
            if node is not None:
                finished = node.batch_complete or (
                    not a.replay and node.episode == a.num_episodes - 1 and node.latest.get("done", False))
                worker_status = ("error" if node.execution_error is not None else
                                 "complete" if finished else "interrupted")
                node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        if node is not None and node.execution_error is not None:
            raise RuntimeError("ROS policy loop failed; inspect worker log") from node.execution_error
    finally:
        if worker is not None:
            worker.close(status=worker_status)


if __name__ == "__main__":
    main()
