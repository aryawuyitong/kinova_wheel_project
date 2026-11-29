"""Publish each grasped-wheel ManiSkill physics step to ROS 2 and RViz.

Run with ROS Humble's /usr/bin/python3. ManiSkill runs in a separate venv process.
This node only publishes simulated state and diagnostic markers; it has no
hardware command publisher. A saved rollout can be replayed without the GPU.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import subprocess
import threading
from pathlib import Path

PREFIX = "GRIPPER_RPC "


class Worker:
    def __init__(self, args):
        command = [str(args.sim_python), "-u", str(Path(__file__).with_name("gripper_worker.py")),
                   "--project-dir", str(args.project_dir), "--output-dir", str(args.output_dir),
                   "--controller", args.controller, "--max-steps", str(args.max_steps),
                   "--seed", str(args.seed)]
        if args.checkpoint:
            command += ["--checkpoint", str(args.checkpoint),
                        "--checkpoint-manifest", str(args.checkpoint_manifest)]
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        environment.pop("PYTHONHOME", None)
        self.log = args.output_dir.with_suffix(".worker.log").open("x", buffering=1)
        self.responses = queue.Queue()
        self.timeout = args.timeout
        self.closed = False
        self.process = None
        self.reader = None
        try:
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=self.log, text=True, bufsize=1,
                                            env=environment, start_new_session=True)
            self.reader = threading.Thread(target=self._read, daemon=True)
            self.reader.start()
            ready = self._receive()
            if ready.get("event") != "ready":
                raise RuntimeError("Unexpected simulator startup response")
            self.metadata = ready["metadata"]
        except BaseException:
            self.close("error")
            raise

    def _read(self):
        try:
            for line in self.process.stdout:
                if line.startswith(PREFIX):
                    try:
                        self.responses.put(json.loads(line[len(PREFIX):]))
                    except json.JSONDecodeError as exc:
                        self.responses.put({"ok": False, "error": f"Malformed worker JSON: {exc}"})
                else:
                    self.log.write(line)
        finally:
            self.responses.put({"ok": False, "error": "Worker exited; inspect .worker.log"})

    def _receive(self):
        try:
            record = self.responses.get(timeout=self.timeout)
        except queue.Empty as exc:
            raise TimeoutError("Worker response timed out; inspect .worker.log") from exc
        if not record.get("ok"):
            raise RuntimeError(record.get("error", "Worker failed"))
        return record

    def call(self, op: str, **kwargs):
        if self.process.poll() is not None:
            raise RuntimeError("Worker process has exited")
        self.process.stdin.write(json.dumps({"op": op, **kwargs}) + "\n")
        self.process.stdin.flush()
        return self._receive()["result"]

    def close(self, status="interrupted"):
        if self.closed:
            return
        self.closed = True
        try:
            if self.process is not None and self.process.poll() is None:
                try:
                    self.process.stdin.write(json.dumps({"op": "close", "status": status}) + "\n")
                    self.process.stdin.flush()
                    self.process.wait(timeout=10)
                except Exception:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait()
        finally:
            if self.reader is not None and self.reader.ident is not None:
                self.reader.join(timeout=2)
            if self.process is not None:
                for stream in (self.process.stdin, self.process.stdout):
                    if stream is not None:
                        stream.close()
            self.log.close()


def load_replay(path: Path, episode: int):
    metadata = None
    frames = []
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL line {number}: {exc}") from exc
            if record.get("event") == "metadata":
                metadata = record
            elif record.get("event") == "frame" and record.get("episode") == episode:
                frames.append(record)
    if metadata is None or not frames:
        raise ValueError("Replay must contain metadata and frames for the selected episode")
    return metadata, frames


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-python", type=Path)
    parser.add_argument("--project-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--controller", choices=["zero", "scripted_insert", "policy"], default="zero")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-manifest", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--hz", type=float, default=10.0)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--start-paused", action="store_true")
    parser.add_argument("--pause-on-hub-contact", action="store_true")
    parser.add_argument("--exit-on-complete", action="store_true")
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--loop", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.hz) or args.hz <= 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Rate and timeout must be positive finite values")
    if args.num_episodes < 1 or not 1 <= args.max_steps <= 100:
        parser.error("Invalid episode count or horizon")
    if args.loop and args.exit_on_complete:
        parser.error("--loop and --exit-on-complete cannot be combined")
    if args.replay:
        if not args.replay.is_file():
            parser.error("Replay JSONL does not exist")
    else:
        for name in ("sim_python", "project_dir", "output_dir"):
            if getattr(args, name) is None:
                parser.error(f"Live mode requires --{name.replace('_', '-')}")
        if not args.sim_python.is_file() or not args.project_dir.is_dir():
            parser.error("Simulation Python or project directory does not exist")
        if args.output_dir.exists():
            parser.error("Output directory already exists")
        args.output_dir.parent.mkdir(parents=True, exist_ok=True)
        if args.controller == "policy" and (
                args.checkpoint is None or not args.checkpoint.is_file() or
                args.checkpoint_manifest is None or not args.checkpoint_manifest.is_file()):
            parser.error("Policy requires both a checkpoint and a matching provenance manifest")
    return args


def main():
    args = parse_args()
    import rclpy
    from geometry_msgs.msg import TransformStamped
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from std_srvs.srv import SetBool, Trigger
    from tf2_ros import TransformBroadcaster
    from visualization_msgs.msg import Marker, MarkerArray

    worker = None
    try:
        if args.replay:
            metadata, frames = load_replay(args.replay, args.episode)
        else:
            print("Starting the gripper ManiSkill worker; see the adjacent .worker.log.", flush=True)
            worker = Worker(args)
            metadata = worker.metadata
            frames = None
        for key in ("robot_urdf", "wheel_mesh", "hub_mesh", "leg_mesh"):
            if not Path(metadata[key]).is_file():
                raise FileNotFoundError(f"RViz asset unavailable on this host: {metadata[key]}")
        rclpy.init()
    except BaseException:
        if worker is not None:
            worker.close("error")
        raise

    class GripperLoop(Node):
        def __init__(self):
            super().__init__("kinova_gripper_repro")
            self.paused = args.start_paused
            self.batch_complete = False
            self.should_exit = False
            self.failure = None
            self.episode = 0
            self.frame_index = 0
            self.contact_paused = False
            self.last_logged = None
            self.latest = frames[0] if frames else worker.call("reset", seed=args.seed, episode=0)
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.scene_pub = self.create_publisher(MarkerArray, "/kinova_gripper/scene", qos)
            self.status_pub = self.create_publisher(String, "/kinova_gripper/status", qos)
            self.joint_pub = self.create_publisher(JointState, "/joint_states", 10)
            self.tf_pub = TransformBroadcaster(self)
            self.create_service(SetBool, "/kinova_gripper/set_paused", self.set_paused)
            self.create_service(Trigger, "/kinova_gripper/step", self.single_step)
            self.create_timer(1 / args.hz, self.tick)
            self.publish()
            self.get_logger().info(
                f"READY mode={'REPLAY' if frames else 'LIVE_ROS_STEPPED'} "
                f"controller={metadata['controller']} paused={self.paused}")

        def set_paused(self, request, response):
            self.paused = bool(request.data)
            response.success = True
            response.message = f"paused={self.paused}"
            return response

        def single_step(self, request, response):
            if not self.paused:
                response.success = False
                response.message = "Pause the loop before a single step"
                return response
            try:
                self.advance()
                self.publish()
                response.success = True
                response.message = f"episode={self.latest['episode']} step={self.latest['step']}"
            except Exception as exc:
                response.success = False
                response.message = str(exc)
                self.failure = exc
            return response

        def advance(self):
            if self.batch_complete:
                return
            if frames:
                self.frame_index += 1
                if self.frame_index >= len(frames):
                    if args.loop:
                        self.frame_index = 0
                        self.contact_paused = False
                    else:
                        self.complete()
                        return
                self.latest = frames[self.frame_index]
            else:
                if self.latest["done"]:
                    self.episode += 1
                    if self.episode >= args.num_episodes:
                        self.complete()
                        return
                    self.contact_paused = False
                    self.latest = worker.call("reset", seed=args.seed + self.episode,
                                              episode=self.episode)
                else:
                    self.latest = worker.call("step")
            force = self.latest.get("hub_contact_force_N")
            if (args.pause_on_hub_contact and not self.contact_paused and
                    force is not None and force > metadata.get("contact_epsilon_N", 0.01)):
                self.paused = self.contact_paused = True
                self.get_logger().info("Wheel-hub actor contact detected; paused for visual inspection")

        def complete(self):
            self.batch_complete = self.paused = True
            self.should_exit = args.exit_on_complete
            self.get_logger().info("BATCH COMPLETE")

        def tick(self):
            try:
                if not self.paused:
                    self.advance()
                self.publish()
            except Exception as exc:
                self.failure = exc
                self.paused = True
                self.get_logger().error(f"Paused after error: {exc}; inspect the worker log")
                if args.exit_on_complete:
                    self.should_exit = True

        def publish(self):
            frame = self.latest
            stamp = self.get_clock().now().to_msg()
            joints = JointState()
            joints.header.stamp = stamp
            joints.name = metadata["joint_names"]
            joints.position = frame["joint_positions"]
            self.joint_pub.publish(joints)

            transforms = []
            for pose_key, child in (("robot_pose_p_qwxyz", "base_link"),
                                    ("wheel_pose_p_qwxyz", "kinova_wheel"),
                                    ("hub_pose_p_qwxyz", "kinova_hub"),
                                    ("leg_pose_p_qwxyz", "kinova_leg")):
                pose = frame[pose_key]
                tf = TransformStamped()
                tf.header.stamp = stamp
                tf.header.frame_id = "world"
                tf.child_frame_id = child
                tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = pose[:3]
                tf.transform.rotation.w, tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z = pose[3:]
                transforms.append(tf)
            self.tf_pub.sendTransform(transforms)

            markers = MarkerArray()
            for marker_id, (mesh_key, pose_key, color) in enumerate((
                    ("wheel_mesh", "wheel_pose_p_qwxyz", (0.18, 0.43, 1.0)),
                    ("hub_mesh", "hub_pose_p_qwxyz", (0.05, 0.86, 0.77)),
                    ("leg_mesh", "leg_pose_p_qwxyz", (0.55, 0.55, 0.6)))):
                pose = frame[pose_key]
                marker = Marker()
                marker.header.stamp = stamp
                marker.header.frame_id = "world"
                marker.ns, marker.id = "assembly", marker_id
                marker.type, marker.action = Marker.MESH_RESOURCE, Marker.ADD
                marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = pose[:3]
                marker.pose.orientation.w, marker.pose.orientation.x, marker.pose.orientation.y, marker.pose.orientation.z = pose[3:]
                marker.mesh_resource = Path(metadata[mesh_key]).resolve().as_uri()
                marker.mesh_use_embedded_materials = False
                marker.scale.x = marker.scale.y = marker.scale.z = 0.001
                marker.color.r, marker.color.g, marker.color.b = color
                marker.color.a = 1.0
                markers.markers.append(marker)
            label = Marker()
            label.header.stamp = stamp
            label.header.frame_id = "world"
            label.ns, label.id = "diagnostics", 10
            label.type, label.action = Marker.TEXT_VIEW_FACING, Marker.ADD
            label.pose.position.x, label.pose.position.y = frame["hub_pose_p_qwxyz"][:2]
            label.pose.position.z = 0.38
            label.pose.orientation.w = 1.0
            label.scale.z = 0.013
            label.color.r = label.color.g = label.color.b = label.color.a = 1.0
            hub = frame.get("hub_contact_force_N")
            leg = frame.get("leg_contact_force_N")
            force_text = ("unmeasured" if hub is None else
                          f"hub={hub:.1f} N leg={leg:.1f} N")
            label.text = (f"{metadata['controller']} seed={frame['seed']} step={frame['step']} "
                          f"paused={self.paused}\n{force_text}; spoke contact unverified")
            markers.markers.append(label)
            self.scene_pub.publish(markers)
            status = String()
            status.data = json.dumps({"mode": "REPLAY" if frames else "LIVE_ROS_STEPPED",
                                      "paused": self.paused, "batch_complete": self.batch_complete,
                                      **frame}, allow_nan=False)
            self.status_pub.publish(status)
            current = (frame["episode"], frame["step"])
            if current != self.last_logged:
                if frame["step"] % 20 == 0 or (hub is not None and hub > 0.01) or frame["done"]:
                    self.get_logger().info(
                        f"seed={frame['seed']} step={frame['step']} {force_text} "
                        f"success={frame['success']} grasped={frame['is_grasped']}")
                self.last_logged = current

    node = None
    outcome = "error"
    try:
        node = GripperLoop()
        while rclpy.ok() and not node.should_exit:
            rclpy.spin_once(node, timeout_sec=0.5)
        outcome = "error" if node.failure else "complete" if node.batch_complete else "interrupted"
    except (KeyboardInterrupt, ExternalShutdownException):
        outcome = ("error" if node and node.failure else
                   "complete" if node and node.batch_complete else "interrupted")
    finally:
        try:
            if node is not None:
                node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        finally:
            if worker is not None:
                worker.close(outcome)
    if node is not None and node.failure is not None:
        raise RuntimeError("ROS gripper loop failed; inspect the worker log") from node.failure


if __name__ == "__main__":
    main()
