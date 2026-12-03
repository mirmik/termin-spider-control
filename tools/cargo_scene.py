"""Generate the Termin cargo scene and exercise it with the native runtime."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from Scripts.SpiderCargo import DOCK_Y, RIDGES, wrap


def component(entity, name):
    return next(c["data"] for c in entity["components"] if c["type"] == name)


def box(template, name, center, size, material=None, angle=0., collision=False):
    entity = deepcopy(template)
    ident = str(uuid.uuid5(uuid.NAMESPACE_URL, f"termin-spider-cargo/{name}"))
    entity.update(uuid=ident, name=name)
    entity["pose"] = {"position": center, "rotation": [math.sin(angle/2), 0., 0., math.cos(angle/2)]}
    if not collision:
        entity["components"] = [c for c in entity["components"] if c["type"] != "ColliderComponent"]
    for entry in entity["components"]:
        entry["source_id"] = f"{ident}-{entry['type']}"
    component(entity, "MeshComponent")["mesh_offset_scale"] = size
    if material:
        component(entity, "MeshRenderer")["material"] = {
            "uuid": f"spider-{material.lower()}-material", "name": material, "type": "uuid", "kind": "tc_material",
        }
    if collision:
        component(entity, "ColliderComponent")["box_size"] = size
    return entity


def cargo_scene(side=0):
    package = json.loads((ROOT / "Scenes/Main.scene").read_text())
    scene = package["scene"]
    scene_id = "3b28cd33-8578-40e0-aa3e-7dc5ff26e88d" if side else "a1629083-7063-4f85-81b7-07f48c6de3cd"
    scene.update(uuid=scene_id, fixed_timestep=.001, time_scale=1.)
    entities = scene["entities"]
    named = {entity["name"]: entity for entity in entities}
    ground = named["Static Ground"]
    component(ground, "MeshComponent")["mesh_offset_scale"] = [19., 34., .5]
    component(ground, "ColliderComponent")["box_size"] = [19., 34., .5]
    ground["pose"]["position"] = [0., -10., -.25]
    physics = component(named["FEM Physics World"], "FEMPhysicsWorldComponent")
    physics.update(backend_id="mujoco", mujoco_noslip_iterations=10)
    camera = named["Main Camera"]
    camera["pose"] = {
        "position": [0., 6.8, 6.9],
        "rotation": [0., -math.sin(math.radians(18)), math.cos(math.radians(18)), 0.],
    }

    generator = named["Spider Generator"]
    generator["components"] = [c for c in generator["components"] if c["type"] == "SpiderBuilderComponent"]
    generator["components"].append({
        "source_id": "cargo-controller", "type": "SpiderCargoComponent",
        "data": {"enabled": True, "fixed_update_priority": -10.},
    })
    body = generator["children"][0]
    rigid = component(body, "FEMRigidBodyComponent")
    rigid["mass"] += 2.
    rigid["inertia_diagonal"] = [a + b for a, b in zip(rigid["inertia_diagonal"], [.64, .60, .32])]
    cargo = box(ground, "Cargo", [0., .14, .47], [.86, 1.06, .24], "Arm", collision=True)
    body["children"].append(cargo)
    add_link_colliders(body, ground)
    if side:
        prepare_side_trial(body, side)

    for i, (start, end, low, high) in enumerate(RIDGES):
        angle = math.atan((high-low)/(end-start))
        # Recess the bottom of each tilted slab below the floor.
        slab_length = math.hypot(end-start, high-low)
        thickness = .24
        center = [0., (start+end)/2 + math.sin(angle)*thickness/2,
                  (low+high)/2 - math.cos(angle)*thickness/2]
        entities.append(box(ground, f"Ridge {i+1}", center, [6.4, slab_length, thickness],
                            "Arm", angle, collision=True))
    entities.append(box(ground, "Delivery pad", [0., DOCK_Y, .008], [3., 2.8, .015], "Leg"))
    for i, (x, y) in enumerate([(3.2, -2.), (5.5, -4.), (5.7, -6.), (5.7, -8.), (5.7, -10.),
                                 (5.7, -12.), (5.7, -14.), (5.5, -16.), (3.2, -18.)]):
        entities.append(box(ground, f"Bypass marker {i+1}", [x, y, .008], [.32, .35, .015], "Leg"))
    return package


def add_link_colliders(entity, ground):
    if entity["name"].endswith(("Coxa Link", "Femur", "Tibia", "Upper Arm", "Forearm")):
        collider = deepcopy(next(c for c in ground["components"] if c["type"] == "ColliderComponent"))
        collider["source_id"] = f"{entity['uuid']}-cargo-link"
        collider["data"]["box_size"] = component(entity, "MeshComponent")["mesh_offset_scale"]
        entity["components"].append(collider)
    for child in entity.get("children", []):
        add_link_colliders(child, ground)


def prepare_side_trial(body, side):
    tilt = math.radians(70 * side)
    body["pose"] = {"position": [0., 0., 2.25],
                    "rotation": [0., math.sin(tilt/2), 0., math.cos(tilt/2)]}
    suffix = "Right Knee Pitch" if side > 0 else "Left Knee Pitch"

    def prepare(entity):
        if entity["name"].endswith(suffix):
            rotator = component(entity, "RotatorComponent")
            rotator["coordinate"][0] *= -1.
            a = math.radians(rotator["coordinate"][0])
            entity["pose"]["rotation"] = [0., math.sin(a/2), 0., math.cos(a/2)]
        if any(c["type"] == "FEMJointServoComponent" for c in entity["components"]):
            servo = component(entity, "FEMJointServoComponent")
            servo["position_control_enabled"] = False
            servo["velocity_gain"] = 4.
        for child in entity.get("children", []):
            prepare(child)

    prepare(body)

def check(package, route):
    from termin.bootstrap import bootstrap_player, shutdown_runtime
    from termin.engine._engine_native.scene import SceneMode
    from termin.physics_fem import FEMPhysicsWorldComponent
    from termin.scene import TcScene
    from termin.scene.python_component import publish_python_components
    from Scripts import SpiderBuilderComponent, SpiderCargoComponent

    data = package["scene"]

    def strip_visuals(entities):
        for entity in entities:
            entity["components"] = [c for c in entity["components"]
                                    if c["type"] not in ("MeshRenderer", "MeshComponent", "CameraComponent", "LightComponent")]
            strip_visuals(entity.get("children", []))

    strip_visuals(data["entities"])
    bootstrap_player()
    publish_python_components([SpiderBuilderComponent, SpiderCargoComponent], owner="spider_control")
    scene = TcScene.create("Cargo headless")
    try:
        scene.load_from_data(data)
        scene.set_mode(SceneMode.PLAY)
        scene.update(0.)
        body = scene.find_entity_by_name("Spider Body")
        world = scene.find_entity_by_name("FEM Physics World").get_component(FEMPhysicsWorldComponent)
        controller = scene.find_entity_by_name("Spider Generator").get_python_component("SpiderCargoComponent")
        if not world.telemetry.initialized:
            raise RuntimeError("The Termin SDK must have the MuJoCo world backend built in")
        if controller is None:
            raise RuntimeError("Cargo controller failed to load")
        if route == "recovery":
            from types import SimpleNamespace
            from termin.base import Action, Key

            for _ in range(4000):
                scene.update(.001)
            pose = np.asarray(body.model_matrix()).reshape(4, 4)
            if controller.status != "Down" or pose[2, 3] > 1.15:
                raise RuntimeError(f"Passive side trial ended in {controller.status} at z={pose[2, 3]:.2f}")
            event = SimpleNamespace(action=Action.PRESS.value, key=Key.R.value, handled=False)
            controller.on_key(event)
            assert event.handled
            time_of_command = controller.elapsed
            steady = 0
            for _ in range(6000):
                scene.update(.001)
                if not world.telemetry.initialized:
                    raise RuntimeError("The physics backend stopped during recovery")
                pose = np.asarray(body.model_matrix()).reshape(4, 4)
                standing = (controller.status == "Parked" and pose[2, 2] > .94
                            and pose[2, 3] > 1.23 and world.telemetry.active_contact_count >= 5)
                steady = steady + 1 if standing else 0
                if steady >= 500:
                    print(f"recovery: {controller.elapsed - time_of_command:.2f} s")
                    return
            raise RuntimeError(f"recovery ended in {controller.status}")
        waypoints = [(0., DOCK_Y)]
        if route == "bypass":
            waypoints = [(5.7, -4.), (5.7, -15.5)] + waypoints
        target = np.array(waypoints.pop(0))
        for index in range(180_000):
            pose = np.asarray(body.model_matrix()).reshape(4, 4)
            offset = target - pose[:2, 3]
            distance = np.linalg.norm(offset)
            if waypoints and distance < .9:
                target = np.array(waypoints.pop(0))
            elif controller.status not in ("Settling", "Down", "Getting up"):
                heading = math.atan2(offset[0], -offset[1])
                yaw = math.atan2(pose[1, 0], pose[0, 0])
                controller.heading = heading if distance > .6 else controller._yaw
                controller.speed = .20 * max(0., math.cos(wrap(heading-yaw)))**2 if distance > .6 else 0.
            scene.update(.001)
            if not world.telemetry.initialized:
                raise RuntimeError(f"Native physics stopped at step {index+1}")
            if controller.status == "Delivered":
                print(f"{route}: {controller.elapsed:.2f} s, base {pose[:3, 3].round(2)}")
                return
            if controller.status in ("IK stalled", "Touchdown stalled", "Down"):
                break
        raise RuntimeError(f"{route}: {controller.status}, t={controller.elapsed:.2f}, base {pose[:3, 3].round(2)}")
    finally:
        controller = None
        scene.destroy()
        shutdown_runtime()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", choices=("direct", "bypass", "recovery"))
    parser.add_argument("--side-trial", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    side_trial = args.side_trial or args.check == "recovery"
    package = cargo_scene(side=int(side_trial))
    if args.check:
        check(package, args.check)
    else:
        output = args.output or ROOT / "Scenes" / ("CargoSideTrial.scene" if side_trial else "CargoRun.scene")
        output.write_text(json.dumps(package, indent=2) + "\n")
        print(output)


if __name__ == "__main__":
    main()
