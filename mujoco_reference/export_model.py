"""Export the saved SpiderBuilder hierarchy, in its authored initial pose, to MJCF."""
import argparse
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "Scenes/Main.scene"
MODEL = ROOT / "spider.xml"


def walk(entities):
    for entity in entities:
        yield entity
        yield from walk(entity.get("children", []))


def component(entity, kind):
    return next(c["data"] for c in entity["components"] if c["type"] == kind)


def numbers(values):
    return " ".join(format(float(v), ".16g") for v in values)


def transform(entity):
    pose = entity["pose"]
    x, y, z, w = pose["rotation"]
    return dict(pos=numbers(pose["position"]), quat=numbers((w, x, y, z)))


def geometry(entity, frame, color, mesh_asset, material_colors):
    for c in entity["components"]:
        d = c["data"]
        if c["type"] == "MeshComponent":
            mesh_name = d["mesh"]["name"]
            scale = d["mesh_offset_scale"]
            shape = {"Cube": "box", "Sphere": "sphere"}.get(mesh_name)
            rgba = color
            if shape is None:
                visual = dict(type="mesh", mesh=mesh_asset(mesh_name, scale))
                material = component(entity, "MeshRenderer")["material"]["name"]
                rgba = material_colors[material]
            else:
                size = [v / 2 for v in scale]
                visual = dict(type=shape, size=numbers(size[:1] if shape == "sphere" else size))
            ET.SubElement(frame, "geom", **visual, pos=numbers(d["mesh_offset_position"]),
                          euler=numbers(map(math.radians, d["mesh_offset_euler"])),
                          rgba=rgba, contype="0", conaffinity="0", group="1")
        elif c["type"] == "ColliderComponent":
            shape = {"Box": "box", "Sphere": "sphere"}[d["collider_type"]]
            size = [v / 2 for v in d["box_size"]]
            ET.SubElement(frame, "geom", name=entity["name"], type=shape,
                          size=numbers(size[:1] if shape == "sphere" else size), group="3")


def inertia(body, entity, **pose):
    rb = component(entity, "FEMRigidBodyComponent")
    ET.SubElement(body, "inertial", mass=str(rb["mass"]), diaginertia=numbers(rb["inertia_diagonal"]), **pose)


def export(source, destination):
    scene = json.loads(source.read_text())["scene"]
    entities = {e["name"]: e for e in walk(scene["entities"])}
    world = component(entities["FEM Physics World"], "FEMPhysicsWorldComponent")
    model = ET.Element("mujoco", model="Termin Spider")
    ET.SubElement(model, "compiler", angle="radian", inertiafromgeom="false")
    ET.SubElement(model, "option", timestep=str(scene["fixed_timestep"]), gravity=numbers(world["gravity"]),
                  integrator="Euler", cone="elliptic")
    ET.SubElement(ET.SubElement(model, "default"), "geom", condim="3",
                  friction=numbers([world["contact_friction_coefficient"], 0, 0]))
    visual = ET.SubElement(model, "visual")
    ET.SubElement(visual, "headlight", ambient=".45 .45 .45", diffuse=".65 .65 .65")
    assets = ET.SubElement(model, "asset")
    registered = set()
    project = source.resolve().parents[1]
    material_colors = {p.stem: numbers(json.loads(p.read_text())["uniforms"]["u_color"])
                       for p in (project / "Materials").glob("*.material")}

    def mesh_asset(name, scale):
        # MuJoCo stores scale on the asset, so differently sized links need separate entries.
        key = name + "-" + numbers(scale).replace(" ", "x")
        if key not in registered:
            path = project / "Models" / "Spider" / (name + ".obj")
            ET.SubElement(assets, "mesh", name=key, scale=numbers(scale),
                          file=os.path.relpath(path, destination.resolve().parent))
            registered.add(key)
        return key

    wb = ET.SubElement(model, "worldbody")
    ET.SubElement(wb, "light", pos="0 -2 5", dir="0 .3 -1", castshadow="false")
    ET.SubElement(model, "statistic", center="0 0 0.75", extent="2.4")
    ground = entities["Static Ground"]
    geometry(ground, ET.SubElement(wb, "frame", **transform(ground)), ".10 .12 .16 1",
             mesh_asset, material_colors)
    actuators = ET.SubElement(model, "actuator")

    def append(entity, parent, color):
        name = entity["name"]
        kinds = {c["type"] for c in entity["components"]}
        if "FEMArticulationComponent" in kinds:
            frame = ET.SubElement(parent, "body", name=name, **transform(entity))
            ET.SubElement(frame, "freejoint", name="base")
            inertia(frame, entity, pos="0 0 0")
        elif "RotatorComponent" in kinds:
            r = component(entity, "RotatorComponent")
            s = component(entity, "FEMJointServoComponent")
            limit = component(entity, "FEMArticulationMotorComponent")["maximum_effort"]
            scale = float(r["coordinate_scale"])
            frame = ET.SubElement(parent, "body", name=name, **transform(entity))
            # The serialized quaternion already contains q0. ref gives q its absolute reading.
            joint = ET.SubElement(frame, "joint", name=name, axis=numbers(r["axis"]),
                                  ref=str(scale*r["coordinate"][0]))
            if "FEMJointLimitComponent" in kinds:
                stops = component(entity, "FEMJointLimitComponent")
                if stops["enabled"] and stops["minimum_enabled"] and stops["maximum_enabled"]:
                    joint.set("range", numbers([scale*stops["minimum_coordinate"],
                                                scale*stops["maximum_coordinate"]]))
            link, = entity["children"]
            inertia(frame, link, **transform(link))
            kp, kd = s["position_gain"], s["velocity_gain"]
            # ctrl is the target increment (rad) from the saved servo target.
            ET.SubElement(actuators, "general", name=name, joint=name, gainprm=str(kp), biastype="affine",
                          biasprm=numbers([kp*s["target_coordinate"]*scale, -kp, -kd]),
                          forcerange=numbers([-limit, limit]))
        else:
            frame = ET.SubElement(parent, "frame", **transform(entity))
        if "Shoulder" in name:
            color = ".96 .46 .12 1"
        elif "Coxa Yaw" in name:
            color = ".62 .66 .78 1"
        geometry(entity, frame, ".12 .14 .18 1" if "RotatorComponent" in kinds else color,
                 mesh_asset, material_colors)
        if name.endswith(("Foot Contact", "Hand Effector")):
            ET.SubElement(frame, "site", name=name, size=".005", group="4")
        for child in entity.get("children", []):
            append(child, frame, color)

    append(entities["Spider Body"], wb, ".50 .54 .66 1")
    ET.indent(model)
    destination.write_text(ET.tostring(model, encoding="unicode") + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=MODEL)
    args = parser.parse_args()
    export(args.scene, args.output)
