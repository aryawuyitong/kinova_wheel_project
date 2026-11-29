"""Prepare a display-only RViz scene for the gripper-held-wheel Kinova task.

The generated URDF is a copy for visualization. It does not alter the source
robot, its collision geometry, or the ManiSkill environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET


ROBOT_URDF = Path(
    "kinova_wheel/assets/robots/kinova_gen3_robotiq_2f85/"
    "kinova_gen3_robotiq_2f85.urdf"
)
ASSEMBLY_ASSETS = Path("kinova_wheel/assets/custom/wheel_and_mount")
ASSEMBLY_MESHES = {
    "wheel": "wheel_gripper.stl",
    "hub": "wheel_mount_hub.stl",
    "leg": "wheel_mount_leg.stl",
}


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def make_display_urdf(source: Path) -> tuple[str, list[str], list[Path]]:
    tree = ET.parse(source)
    robot = tree.getroot()
    if robot.tag != "robot":
        raise ValueError(f"Expected a URDF robot root in {source}")
    if robot.find("./link[@name='robotiq_arg2f_base_link']") is None:
        raise ValueError("Source URDF does not contain the Robotiq gripper")
    if robot.find("./link[@name='base_link']") is None:
        raise ValueError("Source URDF does not contain base_link")

    # The copied URDF is visual-only. No collision or inertia is needed by RViz.
    for link in robot.findall("link"):
        for element in list(link):
            if element.tag in {"collision", "inertial"}:
                link.remove(element)
    # The simulator reports all 13 active joint positions. Removing mimic tags
    # from this display copy makes robot_state_publisher use those measured
    # positions for every finger linkage rather than deriving idealized angles.
    for joint in robot.findall("joint"):
        for mimic in list(joint.findall("mimic")):
            joint.remove(mimic)
    for index, material in enumerate(robot.iter("material")):
        if not material.get("name"):
            material.set("name", f"display_material_{index}")

    mesh_paths: list[Path] = []
    for mesh in robot.iter("mesh"):
        filename = mesh.get("filename")
        if not filename:
            raise ValueError("A URDF mesh is missing its filename")
        if "://" in filename:
            raise ValueError(f"Expected a project-relative mesh path: {filename}")
        path = (source.parent / filename).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        mesh.set("filename", path.as_uri())
        mesh_paths.append(path)

    joints = [
        joint.attrib["name"]
        for joint in robot.findall("joint")
        if joint.get("type") != "fixed"
    ]
    if len(joints) != 13 or "finger_joint" not in joints:
        raise ValueError(f"Unexpected independent joint set: {joints}")
    return ET.tostring(robot, encoding="unicode"), joints, mesh_paths


RVIZ_CONFIG = """Panels:
  - Class: rviz_common/Displays
    Name: Displays
Visualization Manager:
  Class: ""
  Global Options:
    Background Color: 35; 35; 35
    Fixed Frame: world
    Frame Rate: 30
  Displays:
    - Class: rviz_default_plugins/Grid
      Name: Grid
      Enabled: true
      Cell Size: 0.1
      Plane Cell Count: 20
    - Class: rviz_default_plugins/MarkerArray
      Name: Wheel, hub, leg, and diagnostics
      Enabled: true
      Topic:
        Value: /kinova_gripper/scene
        Reliability Policy: Reliable
        Durability Policy: Transient Local
        History Policy: Keep Last
        Depth: 1
    - Class: rviz_default_plugins/RobotModel
      Name: Kinova arm and Robotiq gripper
      Enabled: true
      Description Source: Topic
      Description Topic:
        Value: /robot_description
        Reliability Policy: Reliable
        Durability Policy: Transient Local
        History Policy: Keep Last
        Depth: 1
      Visual Enabled: true
      Collision Enabled: false
  Tools:
    - Class: rviz_default_plugins/Interact
    - Class: rviz_default_plugins/MoveCamera
    - Class: rviz_default_plugins/Select
  Views:
    Current:
      Class: rviz_default_plugins/Orbit
      Distance: 0.7
      Pitch: 0.45
      Yaw: 0.8
      Focal Point:
        X: 0.09
        Y: -0.04
        Z: 0.16
      Target Frame: world
Window Geometry:
  Width: 1600
  Height: 1000
"""


def prepare(project_dir: Path, output_dir: Path) -> dict:
    project_dir = project_dir.resolve()
    output_dir = output_dir.resolve()
    source = project_dir / ROBOT_URDF
    if not source.is_file():
        raise FileNotFoundError(source)
    description, independent_joints, robot_meshes = make_display_urdf(source)
    assembly = {
        name: (project_dir / ASSEMBLY_ASSETS / filename).resolve()
        for name, filename in ASSEMBLY_MESHES.items()
    }
    for path in assembly.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "kinova_gripper_display.urdf").write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n' + description + "\n",
        encoding="utf-8",
    )
    (output_dir / "robot_state.yaml").write_text(
        "/**:\n"
        "  ros__parameters:\n"
        "    use_sim_time: false\n"
        "    robot_description: " + json.dumps(description) + "\n",
        encoding="utf-8",
    )
    (output_dir / "kinova_gripper.rviz").write_text(RVIZ_CONFIG, encoding="utf-8")

    files = {"robot_urdf": source, **{f"{name}_mesh": path for name, path in assembly.items()}}
    manifest = {
        "purpose": "Display-only scene for KinovaWheelMountGripper-v1",
        "robot_uid": "kinova_wheel_gen3_robotiq_2f85",
        "robot_urdf": str(source),
        "independent_urdf_joints": independent_joints,
        "scene_topic": "/kinova_gripper/scene",
        "fixed_frame": "world",
        "assembly_mesh_scale": 0.001,
        "assembly_meshes": {name: str(path) for name, path in assembly.items()},
        "visual_mesh_count": len(robot_meshes),
        "source_sha256": {key: sha256(path) for key, path in files.items()},
    }
    (output_dir / "scene_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare(args.project_dir, args.output_dir)
    print(f"Prepared gripper RViz scene in {args.output_dir.resolve()}")
    print(f"Robot UID: {manifest['robot_uid']}")
    print(f"Independent URDF joints: {len(manifest['independent_urdf_joints'])}")
    print("Source robot, simulator collision geometry, and environment were not modified.")


if __name__ == "__main__":
    main()
