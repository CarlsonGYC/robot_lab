"""Build a repeatable set of back-mounted cylinder payloads for the Go2, welded or loosely clamped."""

import hashlib
import os
import random
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


def rod_dimensions(seed: int = 42):
    """Nominal plus 16 stratified samples, paired independently across dimensions."""
    rng = random.Random(seed)
    count = 16

    def sample(low, high):
        values = [low + (high - low) * (i + rng.random()) / count for i in range(count)]
        rng.shuffle(values)
        return values

    return [
        (1.5, 0.480, 0.0, 0.0),
        *zip(sample(1.40, 1.60), sample(0.43, 0.53), sample(-0.03, 0.03), sample(-0.015, 0.015), strict=True),
    ]


ROD_MOUNT_JOINTS = ("rod_roll_joint", "rod_pitch_joint")
"""Hinges of the compliant mount, about the trunk x then y axes, in that order."""
ROD_MOUNT_LIMIT_RAD = 0.2
ROD_MOUNT_ARMATURE = 0.02
"""kg*m^2 per hinge: about 5% of the 1.5 m rod's inertia about its base, but it keeps the 4-6 cm no-rod stubs
stable at 5 ms steps with the stiffest sampled spring (natural frequency below 30 Hz)."""
GIMBAL_MASS_KG = 0.005


def rod_urdf(source: Path, length: float, mass: float, x: float, y: float, compliant: bool = False) -> Path:
    """Add the rod link. Keep the mount frame common across all MJWarp worlds.

    compliant=False welds the rod to the trunk. compliant=True hinges it about the trunk x and y axes through a
    5 g gimbal link (ROD_MOUNT_JOINTS), at the same mount frame, for a clamp that is not fully tight; the
    environment supplies the spring and damper. Both joints are limited to +-0.2 rad.
    """
    tree = ET.parse(source)
    robot = tree.getroot()
    for mesh in robot.iter("mesh"):
        relative = mesh.attrib["filename"].removeprefix("package://go2_description/")
        mesh.set("filename", str((source.parents[1] / relative).resolve(strict=True)))

    radius = 0.011
    transverse = mass * (3 * radius**2 + length**2) / 12
    axial = mass * radius**2 / 2
    link = ET.SubElement(robot, "link", name="back_rod")
    center = f"{x} {y} {length / 2}"
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz=center, rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=str(mass))
    ET.SubElement(
        inertial, "inertia", ixx=str(transverse), iyy=str(transverse), izz=str(axial), ixy="0", ixz="0", iyz="0"
    )
    for tag in ("visual", "collision"):
        shape = ET.SubElement(link, tag)
        ET.SubElement(shape, "origin", xyz=center, rpy="0 0 0")
        geometry = ET.SubElement(shape, "geometry")
        ET.SubElement(geometry, "cylinder", radius=str(radius), length=str(length))
    if compliant:
        gimbal = ET.SubElement(robot, "link", name="rod_gimbal")
        inertial = ET.SubElement(gimbal, "inertial")
        ET.SubElement(inertial, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(inertial, "mass", value=str(GIMBAL_MASS_KG))
        ET.SubElement(inertial, "inertia", ixx="1e-6", iyy="1e-6", izz="1e-6", ixy="0", ixz="0", iyz="0")
        chain = (("base", "rod_gimbal", ROD_MOUNT_JOINTS[0], "1 0 0", "0 0 0.057"),
                 ("rod_gimbal", "back_rod", ROD_MOUNT_JOINTS[1], "0 1 0", "0 0 0"))
        for parent, child, name, axis, origin in chain:
            joint = ET.SubElement(robot, "joint", name=name, type="revolute")
            ET.SubElement(joint, "parent", link=parent)
            ET.SubElement(joint, "child", link=child)
            ET.SubElement(joint, "origin", xyz=origin, rpy="0 0 0")
            ET.SubElement(joint, "axis", xyz=axis)
            ET.SubElement(joint, "limit", lower=str(-ROD_MOUNT_LIMIT_RAD), upper=str(ROD_MOUNT_LIMIT_RAD),
                          effort="100", velocity="20")
    else:
        joint = ET.SubElement(robot, "joint", name="back_rod_mount", type="fixed")
        ET.SubElement(joint, "parent", link="base")
        ET.SubElement(joint, "child", link="back_rod")
        ET.SubElement(joint, "origin", xyz="0 0 0.057", rpy="0 0 0")

    data = ET.tostring(robot, encoding="utf-8", xml_declaration=True)
    key = hashlib.sha256(data).hexdigest()
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "robot_lab" / "go2_rod" / key
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "go2_description.urdf"
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name, path)
    return path
