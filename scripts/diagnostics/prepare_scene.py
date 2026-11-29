"""Create display-only URDF, robot_state_publisher parameters and RViz config."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    source = a.project_dir.resolve() / "kinova_wheel/assets/robots/kinova_gen3_robotiq_2f85/kinova_gen3_wheel.urdf"
    tree = ET.parse(source)
    robot = tree.getroot()
    for link in robot.findall("link"):
        # Render wheel exactly once, as a marker at its measured simulator pose.
        if link.get("name") == "wheel_link":
            for visual in list(link.findall("visual")):
                link.remove(visual)
        for collision in list(link.findall("collision")):
            link.remove(collision)
    for i, material in enumerate(robot.iter("material")):
        if not material.get("name"):
            material.set("name", f"display_material_{i}")
    for mesh in robot.iter("mesh"):
        filename = mesh.get("filename", "")
        if "://" in filename:
            continue
        path = (source.parent / filename).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        mesh.set("filename", path.as_uri())
    a.output_dir.mkdir(parents=True, exist_ok=True)
    urdf = a.output_dir / "kinova_display.urdf"
    tree.write(urdf, encoding="utf-8", xml_declaration=True)
    xml = urdf.read_text()
    params = "/**:\n  ros__parameters:\n    use_sim_time: false\n    robot_description: " + json.dumps(xml) + "\n"
    (a.output_dir / "robot_state.yaml").write_text(params)
    (a.output_dir / "kinova.rviz").write_text('''Panels:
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
      Name: Wheel hub leg and diagnostics
      Enabled: true
      Topic:
        Value: /kinova_repro/scene
        Reliability Policy: Reliable
        Durability Policy: Transient Local
        History Policy: Keep Last
        Depth: 1
    - Class: rviz_default_plugins/RobotModel
      Name: Kinova arm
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
      Distance: 0.45
      Pitch: 0.4
      Yaw: 0.7
      Focal Point:
        X: 0.05
        Y: 0.0
        Z: 0.125
      Target Frame: world
Window Geometry:
  Width: 1400
  Height: 900
''')
    print(f"Prepared display files in {a.output_dir.resolve()}")
    print("Source robot and collision geometry were not modified.")


if __name__ == "__main__":
    main()
