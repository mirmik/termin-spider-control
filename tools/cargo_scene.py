"""Generate the Termin cargo scene and exercise it with the native runtime."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from Scripts.SpiderCargo import DOCK_Y, LEG_LABELS, MAX_SPEED, RIDGES, course_height, position, wrap

RECOVERY_TILTS = {"right": 90, "left": -90, "belly": 70}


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


def cargo_scene(recovery_pose=None):
    package = json.loads((ROOT / "Scenes/Main.scene").read_text())
    scene = package["scene"]
    scene_id = ("3b28cd33-8578-40e0-aa3e-7dc5ff26e88d" if recovery_pose
                else "a1629083-7063-4f85-81b7-07f48c6de3cd")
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
    if recovery_pose:
        prepare_recovery_trial(body, recovery_pose)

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


def prepare_recovery_trial(body, recovery_pose):
    tilt = math.radians(RECOVERY_TILTS[recovery_pose])
    belly = recovery_pose == "belly"
    body["pose"] = {"position": [0., 0., 2.25 if belly else 2.55],
                    "rotation": [0., math.sin(tilt/2), 0., math.cos(tilt/2)]}
    if not belly:
        return

    def prepare(entity):
        if entity["name"].endswith("Right Knee Pitch"):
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


def check(package, route, pace, recovery_pose=None):
    from termin.player.headless import HeadlessRuntime

    cache = ROOT / ".termin"
    cache.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="cargo-check-", dir=cache) as directory:
        scene_path = Path(directory) / "CargoCheck.scene"
        scene_path.write_text(json.dumps(package), encoding="utf-8")
        runtime = HeadlessRuntime(ROOT, scene_path.relative_to(ROOT).as_posix())
        try:
            runtime.initialize()
            check_runtime(runtime, route, pace, recovery_pose)
        finally:
            runtime.shutdown()


def check_recovery(runtime, recovery_pose, body, world, controller):
    from types import SimpleNamespace
    from termin.base import Action, Key

    for _ in range(4000):
        runtime.step(.001)
    pose = np.asarray(body.model_matrix()).reshape(4, 4)
    if controller.status != "Down" or pose[2, 3] > 1.15:
        raise RuntimeError(f"{recovery_pose}: fall ended in {controller.status} at z={pose[2, 3]:.2f}")
    if recovery_pose in ("left", "right") and (
            abs(pose[2, 2]) > .35 or pose[2, 0] * RECOVERY_TILTS[recovery_pose] >= 0.):
        raise RuntimeError(f"{recovery_pose}: robot did not land on the expected side")
    if recovery_pose == "belly" and pose[2, 2] < .65:
        raise RuntimeError("belly: robot did not land upright")
    event = SimpleNamespace(action=Action.PRESS.value, key=Key.R.value, handled=False)
    controller.on_key(event)
    assert event.handled
    time_of_command = controller.elapsed
    feet = [runtime.scene.find_entity_by_name(f"{label} Foot Contact") for label in LEG_LABELS]
    steady = 0
    for _ in range(7500):
        runtime.step(.001)
        if not world.telemetry.initialized:
            raise RuntimeError("The physics backend stopped during recovery")
        pose = np.asarray(body.model_matrix()).reshape(4, 4)
        standing = (controller.status == "Parked" and pose[2, 2] > .94
                    and pose[2, 3] > 1.20 and world.telemetry.active_contact_count >= 3)
        if standing:
            tips = (position(foot) for foot in feet)
            standing = sum(abs(z - controller._tip_radius - course_height(x, y)) < .035
                           for x, y, z in tips) >= 5
        steady = steady + 1 if standing else 0
        if steady >= 500:
            break
    else:
        raise RuntimeError(f"{recovery_pose}: recovery ended in {controller.status}")

    duration = controller.elapsed - time_of_command
    start = position(body)
    controller.on_key(SimpleNamespace(action=Action.PRESS.value, key=Key.W.value, handled=False))
    for _ in range(3000):
        runtime.step(.001)
    moved = np.linalg.norm(position(body)[:2] - start[:2])
    if controller.status != "Walking" or moved < .15:
        raise RuntimeError(f"{recovery_pose}: could not resume walking, moved {moved:.2f} m")
    print(f"recovery {recovery_pose}: {duration:.2f} s, then walked {moved:.2f} m")


def check_runtime(runtime, route, pace, recovery_pose):
    from termin.physics_fem import FEMPhysicsWorldComponent

    scene = runtime.scene
    body = scene.find_entity_by_name("Spider Body")
    world = scene.find_entity_by_name("FEM Physics World").get_component(FEMPhysicsWorldComponent)
    controller = scene.find_entity_by_name("Spider Generator").get_python_component("SpiderCargoComponent")
    if not world.telemetry.initialized:
        raise RuntimeError("The MuJoCo physics world did not initialize. Check the project module and SDK compatibility.")
    if controller is None:
        raise RuntimeError("Cargo controller failed to load")
    if route == "recovery":
        return check_recovery(runtime, recovery_pose, body, world, controller)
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
            controller.speed = pace * max(0., math.cos(wrap(heading-yaw)))**2 if distance > .6 else 0.
        runtime.step(.001)
        if not world.telemetry.initialized:
            raise RuntimeError(f"Native physics stopped at step {index+1}")
        if controller.status == "Delivered":
            print(f"{route}: {controller.elapsed:.2f} s, base {pose[:3, 3].round(2)}")
            return
        if controller.status in ("IK stalled", "Touchdown stalled", "Down"):
            break
    raise RuntimeError(f"{route}: {controller.status}, t={controller.elapsed:.2f}, base {pose[:3, 3].round(2)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", choices=("direct", "bypass", "recovery"))
    parser.add_argument("--pace", type=float, help="Target speed in m/s for a route check")
    parser.add_argument("--side-trial", action="store_true")
    parser.add_argument("--recovery-pose", choices=RECOVERY_TILTS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.pace is not None and (args.check not in ("direct", "bypass") or not 0. < args.pace <= MAX_SPEED):
        parser.error(f"--pace requires a route check and a speed greater than zero up to {MAX_SPEED:g} m/s")
    if args.recovery_pose and not (args.side_trial or args.check == "recovery"):
        parser.error("--recovery-pose requires --side-trial or --check recovery")
    if args.check == "recovery" and args.recovery_pose is None:
        # Each trial owns a fresh player session and project module registry.
        for pose in RECOVERY_TILTS:
            subprocess.run([sys.executable, __file__, "--check", "recovery", "--recovery-pose", pose],
                           check=True)
    elif args.check == "recovery":
        check(cargo_scene(args.recovery_pose), args.check, 0., args.recovery_pose)
    elif args.check:
        check(cargo_scene(), args.check, args.pace if args.pace is not None else .20)
    else:
        package = cargo_scene((args.recovery_pose or "right") if args.side_trial else None)
        output = args.output or ROOT / "Scenes" / ("CargoSideTrial.scene" if args.side_trial else "CargoRun.scene")
        output.write_text(json.dumps(package, indent=2) + "\n")
        print(output)


if __name__ == "__main__":
    main()
