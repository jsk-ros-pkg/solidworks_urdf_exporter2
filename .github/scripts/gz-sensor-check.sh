#!/usr/bin/env bash
# Check the Gazebo sensors of an exported ROS 2 package while its
# gz_sim.launch.py is running:
#   * every contact sensor names collisions Gazebo's URDF conversion really
#     produces on the sensor's link (`xacro` + `gz sdf -p`), and
#   * every IMU reaches ROS through the bridge, with its link as frame_id and
#     an acceleration of about g (the robot is held still).
#
#   .github/scripts/gz-sensor-check.sh <package share dir> <package name>
#
# Needs a sourced ROS 2 workspace with the package installed.
set -eo pipefail
share=$1
pkg=$2
urdf=$(mktemp --suffix=.urdf)
sdf=$(mktemp --suffix=.sdf)
xacro "$share/urdf/${pkg}_control.urdf.xacro" plugin:=gz_ros2_control/GazeboSimSystem > "$urdf"
gz sdf -p "$urdf" > "$sdf"

python3 - "$urdf" "$sdf" <<'PY'
import sys
import xml.etree.ElementTree as ET

urdf, sdf = (ET.parse(p).getroot() for p in sys.argv[1:])
failed = False
for link in sdf.iter("link"):
    collisions = {c.get("name") for c in link.findall("collision")}
    for sensor in link.findall("sensor[@type='contact']"):
        for c in sensor.findall("contact/collision"):
            ok = c.text in collisions
            failed |= not ok
            print("{} contact {!r}: collision {!r} on link {!r}{}".format(
                "OK  " if ok else "FAIL", sensor.get("name"), c.text, link.get("name"),
                "" if ok else "; Gazebo has " + str(sorted(collisions))))
declared = len(urdf.findall(".//sensor[@type='contact']"))
found = len(sdf.findall(".//sensor[@type='contact']"))
if declared != found:
    failed = True
    print("FAIL {} contact sensor(s) declared, {} in the converted SDF".format(declared, found))
sys.exit(1 if failed else 0)
PY

python3 - "$urdf" <<'PY' > /tmp/imus.txt
import sys
import xml.etree.ElementTree as ET

for gazebo in ET.parse(sys.argv[1]).getroot().findall("gazebo"):
    for sensor in gazebo.findall("sensor[@type='imu']"):
        print(sensor.findtext("topic"), gazebo.get("reference"))
PY
while read -r topic link; do
  # --no-lost-messages: otherwise a dropped message is reported on stdout
  # ("A message was lost!!!" and tab-indented counts) and the YAML read
  # below fails on it, depending only on timing
  timeout 30 ros2 topic echo --once --no-lost-messages "$topic" \
    sensor_msgs/msg/Imu > /tmp/imu.txt
  python3 - "$topic" "$link" /tmp/imu.txt <<'PY'
import math
import sys

import yaml

topic, link, path = sys.argv[1:]
msg = yaml.safe_load(open(path).read().split("---")[0])
a = msg["linear_acceleration"]
norm = math.sqrt(a["x"] ** 2 + a["y"] ** 2 + a["z"] ** 2)
ok = msg["header"]["frame_id"] == link and abs(norm - 9.8) < 0.5
print("{} imu {}: frame_id={!r} (want {!r}) |a|={:.3f}".format(
    "OK  " if ok else "FAIL", topic, msg["header"]["frame_id"], link, norm))
sys.exit(0 if ok else 1)
PY
done < /tmp/imus.txt
