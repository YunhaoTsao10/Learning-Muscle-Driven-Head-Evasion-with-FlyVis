"""Build the task model (fixed torso, 2 ms step, head camera and collision sphere) from the original Neck6D XML."""
import os
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT_JOINTS = ("spine_tx", "spine_ty", "spine_tz", "gndpitch", "gndroll", "gndyaw")


class Neck6DBuilder:
    def __init__(self, src_xml, out_xml):
        self.src_xml = Path(src_xml)
        self.out_xml = Path(out_xml)
        self.tree = ET.parse(self.src_xml)
        self.root = self.tree.getroot()

    def build(self):
        self._fix_options()
        self._fix_torso()
        self._disable_skeleton_contacts()
        self._remove_keyframe()
        self._add_task_elements()
        ET.indent(self.tree, space="  ")
        # write to a private file, then rename: parallel env processes may build at once
        tmp = self.out_xml.with_suffix(f".{os.getpid()}.tmp")
        self.tree.write(tmp)
        os.replace(tmp, self.out_xml)
        return self.out_xml

    def _body(self, name):
        return self.root.find(f".//body[@name='{name}']")

    def _fix_options(self):
        option = self.root.find("option")
        option.attrib.pop("collision", None)
        # The original 5 ms step diverges under strong co-activation on
        # MuJoCo 3.2.x (stiff muscles + light vertebrae); 2 ms with the
        # implicitfast integrator is stable on both 3.2.5 and 4.0.
        option.set("timestep", "0.002")
        option.set("integrator", "implicitfast")
        size = self.root.find("size")
        if size is not None:
            size.attrib.pop("nkey", None)

    def _fix_torso(self):
        spine = self._body("spine")
        for joint in list(spine.findall("joint")):
            if joint.get("name") in ROOT_JOINTS:
                spine.remove(joint)
        # The original file soft-locks these joints with equality constraints.
        for equality in self.root.findall("equality"):
            for eq in list(equality):
                if eq.get("joint1") in ROOT_JOINTS:
                    equality.remove(eq)

    def _disable_skeleton_contacts(self):
        for geom in self.root.iter("geom"):
            geom.set("contype", "0")
            geom.set("conaffinity", "0")

    def _remove_keyframe(self):
        for key in self.root.findall("keyframe"):
            self.root.remove(key)

    def _add_task_elements(self):
        skull = self._body("skull")
        # Skull frame follows OpenSim: +x anterior, +y superior, +z right.
        # A MuJoCo camera looks along its local -z, so xyaxes="0 0 1 0 1 0"
        # makes the camera look anterior with +y up.
        ET.SubElement(skull, "site", name="head_center", pos="0.02 0.07 0",
                      size="0.01", rgba="0 1 0 1", group="3")
        ET.SubElement(skull, "camera", name="eye_cam", pos="0.11 0.09 0",
                      xyaxes="0 0 1 0 1 0", fovy="90")
        ET.SubElement(skull, "geom", name="head_collider", type="sphere",
                      pos="0.02 0.07 0", size="0.095", rgba="0.2 0.6 1 0.15",
                      contype="0", conaffinity="0", group="3", mass="0")

        world = self.root.find("worldbody")
        target = ET.SubElement(world, "body", name="target", mocap="true",
                               pos="1.5 0 0.5")
        ET.SubElement(target, "geom", name="target_geom", type="sphere",
                      size="0.05", rgba="0.9 0.1 0.1 1",
                      contype="0", conaffinity="0")
        ET.SubElement(world, "camera", name="side_cam", pos="0 -1.4 0.45",
                      xyaxes="1 0 0 0 0 1")
