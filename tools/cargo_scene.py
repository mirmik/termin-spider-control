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

# At 95 degrees the raised manipulators settle onto the side after a free drop.
RECOVERY_TILTS = {"right": 95, "left": -95, "belly": 70, "back": 180}
COURSE_DOCK_Y = -88.
ROLLER_LANES = ((1., -44.), (-1., -52.))
PENDULUM_GATES = ((-1., -65.), (1., -76.))
GANTRY_DECK = .46
GANTRY_WIDTH = 7.6
COURSE_WAYPOINTS = ((2.65, -4.5), (2.65, -6.5), (-2.65, -11.5), (-2.65, -13.5),
                    (0., -17.), (0., -24.), (0., -34.), (0., -54.),
                    (1.65, -60.), (1.65, -67.), (-1.65, -72.5), (-1.65, -78.5), (0., -84.))
YARD_DOCK_Y = -27.
YARD_WAYPOINTS = ((.9, -4.5), (0., -9.), (0., -21.5), (-.6, -24.3))
BRIDGE_HEIGHT = .42
SERVICE_STEP_SIZE = (3.8, 3.2, .30)
SERVICE_STEP_CENTER = (-5.7, -7.9, SERVICE_STEP_SIZE[2] / 2)
CLIMB_CRATE_SIZE = (4.25, 3.6, .50)
CLIMB_CRATE_CENTER = (-4.8, 1.8, CLIMB_CRATE_SIZE[2] / 2)
YARD_CHECKS = ("yard", "yard-crates", "yard-step", "yard-climb", "yard-climb-from-start",
               "yard-climb-release", "yard-climb-release-from-start", "yard-push")
STAGING_CRATES = (
    ("Staging crate 1", (4.5, -3.1, .31)),
    ("Staging crate 2", (5.35, -3.55, .31)),
    ("Staging crate 3", (4.5, -3.1, .93)),
)


def component(entity, name):
    return next(c["data"] for c in entity["components"] if c["type"] == name)


def box(template, name, center, size, material=None, angle=0., collision=False, *, cast_shadow=None):
    entity = deepcopy(template)
    ident = str(uuid.uuid5(uuid.NAMESPACE_URL, f"termin-spider-cargo/{name}"))
    entity.update(uuid=ident, name=name)
    entity["pose"] = {"position": center, "rotation": [math.sin(angle/2), 0., 0., math.cos(angle/2)]}
    if not collision:
        entity["components"] = [c for c in entity["components"] if c["type"] != "ColliderComponent"]
    for entry in entity["components"]:
        entry["source_id"] = f"{ident}-{entry['type']}"
    component(entity, "MeshComponent")["mesh_offset_scale"] = size
    renderer = component(entity, "MeshRenderer")
    if cast_shadow is not None:
        renderer["cast_shadow"] = cast_shadow
    if material:
        renderer["material"] = {
            "uuid": f"spider-{material.lower()}-material", "name": material, "type": "uuid", "kind": "tc_material",
        }
    if collision:
        component(entity, "ColliderComponent")["box_size"] = size
    return entity


def heading_marker(ground):
    # Local -Y is the spider's forward direction. The pivot is the target body centre.
    marker = box(ground, "Target heading", (0., 0., 0.), (.095, 1.30, .035),
                 "Heading", cast_shadow=False)
    component(marker, "MeshComponent")["mesh_offset_position"] = [0., -.70, 0.]
    marker.update(visible=False, pickable=False, selectable=False)
    marker["children"] = []
    for side, sign in (("Left", -1), ("Right", 1)):
        wing = box(ground, f"Heading arrow {side}", (sign * .14, -1.17, 0.),
                   (.105, .50, .04), "Heading", cast_shadow=False)
        angle = -sign * math.radians(35.)
        wing["pose"]["rotation"] = [0., 0., math.sin(angle/2), math.cos(angle/2)]
        wing.update(visible=False, pickable=False, selectable=False)
        marker["children"].append(wing)
    return marker


def ramp(template, name, start, end, low, high, width, material, *, cast_shadow=None):
    angle = math.atan2(low - high, start - end)
    thickness = .24
    center = [0., (start + end)/2 + math.sin(angle)*thickness/2,
              (low + high)/2 - math.cos(angle)*thickness/2]
    return box(template, name, center, [width, math.hypot(end - start, high - low), thickness],
               material, angle, collision=True, cast_shadow=cast_shadow)


def cargo_scene(recovery_pose=None, *, yard=False, course=False):
    package = json.loads((ROOT / "Scenes/Main.scene").read_text())
    scene = package["scene"]
    scene_id = ("3b28cd33-8578-40e0-aa3e-7dc5ff26e88d" if recovery_pose
                else "a1629083-7063-4f85-81b7-07f48c6de3cd")
    if yard:
        scene_id = "32a0f958-5f5c-59f9-90dc-ceffd32f438b"
    if course:
        scene_id = "41974503-cea0-4519-89f2-f17b2dfc9d2c"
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
    cargo = box(ground, "Cargo", [0., .14, .47], [.86, 1.06, .24], "Arm",
                collision=True, cast_shadow=True if yard or course else None)
    body["children"].append(cargo)
    add_link_colliders(body, ground)
    entities.append(heading_marker(ground))
    if recovery_pose:
        prepare_recovery_trial(body, recovery_pose)

    if yard or course:
        configure_yard_view(scene, camera, named["Directional Key Light"])
        if course:
            build_obstacle_course(scene, ground)
        else:
            build_yard(scene, ground)
        return package

    for i, (start, end, low, high) in enumerate(RIDGES):
        entities.append(ramp(ground, f"Ridge {i+1}", start, end, low, high, 6.4, "Arm"))
    entities.append(box(ground, "Delivery pad", [0., DOCK_Y, .008], [3., 2.8, .015], "Leg"))
    for i, (x, y) in enumerate([(3.2, -2.), (5.5, -4.), (5.7, -6.), (5.7, -8.), (5.7, -10.),
                                 (5.7, -12.), (5.7, -14.), (5.5, -16.), (3.2, -18.)]):
        entities.append(box(ground, f"Bypass marker {i+1}", [x, y, .008], [.32, .35, .015], "Leg"))
    return package


def configure_yard_view(scene, camera, light):
    from termin.geombase import Quat, Vec3

    eye = Vec3(0., 6.5, 8.)
    rotation = Quat.look_rotation(Vec3(0., -2., .7) - eye)
    camera["pose"] = {"position": [eye.x, eye.y, eye.z],
                      "rotation": [rotation.x, rotation.y, rotation.z, rotation.w]}
    component(camera, "CameraComponent")["fov_x_degrees"] = 68.
    rotation = Quat.look_rotation(Vec3(-.6, -.55, -1.))
    light["pose"]["rotation"] = [rotation.x, rotation.y, rotation.z, rotation.w]
    # One map covers the visible course and avoids the OpenGL slot overlap (Termin #3997).
    component(light, "LightComponent").update(
        color=[1., .94, .84], intensity=2.8, shadows_enabled=True,
        cascade_count=1, cascade_blend=False, shadows_map_resolution=2048, max_distance=32.,
    )
    render_state = scene["extensions"]["render_state"]
    render_state["lighting"].update(ambient_color=[.72, .82, 1.], ambient_intensity=.65)
    render_state["background_color"] = [.036, .049, .065, 1.]
    render_state["skybox"]["color"] = render_state["background_color"]



def build_yard(scene, ground):
    entities = scene["entities"]
    terrain = {
        "name": "Walkable Terrain",
        "uuid": "26095ec2-0fc0-59ed-800f-ae58bb09b420",
        "pose": {"position": [0., 0., 0.], "rotation": [0., 0., 0., 1.]},
        "components": [],
        "children": [
            box(ground, "Receiving apron", [0., -3., -.25], [17., 20., .5],
                "YardConcrete", collision=True, cast_shadow=True),
            box(ground, "Drainage trench", [0., -14.3, -.9], [17., 2.6, .5], "YardConcrete", collision=True),
            box(ground, "Dispatch apron", [0., -24.8, -.25], [17., 18.4, .5],
                "YardConcrete", collision=True, cast_shadow=True),
            ramp(ground, "Entry ramp", -6.5, -11.2, 0., BRIDGE_HEIGHT, 6.6, "YardSteel", cast_shadow=True),
            box(ground, "Bridge deck", [0., -14.5, BRIDGE_HEIGHT - .12], [6.6, 6.6, .24],
                "YardSteel", collision=True, cast_shadow=True),
            ramp(ground, "Exit ramp", -17.8, -22.5, BRIDGE_HEIGHT, 0., 6.6, "YardSteel", cast_shadow=True),
            box(ground, "Service step", SERVICE_STEP_CENTER, SERVICE_STEP_SIZE,
                "YardSteel", collision=True, cast_shadow=True),
        ],
    }
    entities.remove(ground)
    entities.append(terrain)
    entities.append(box(ground, "Delivery pad", [0., YARD_DOCK_Y, .008], [3., 2.8, .015], "Leg"))
    for i, (x, y) in enumerate(((.5, -2.), (.9, -3.2), (.95, -4.4), (.58, -5.6),
                                (-.37, -23.3), (-.6, -24.3), (-.35, -25.4))):
        entities.append(box(ground, f"Lane marker {i + 1}", [x, y, .008], [.18, .38, .015], "Arm"))

    for x, side in ((-1., "West"), (1., "East")):
        edge = x * 3.18
        entities.append(box(ground, f"{side} bridge rail", [edge, -14.5, .99], [.18, 6.4, .18],
                            "Arm", collision=True, cast_shadow=True))
        for index, y in enumerate((-11.4, -13.5, -15.5, -17.6)):
            entities.append(box(ground, f"{side} rail post {index + 1}", [edge, y, .72],
                                [.22, .22, .60], "Body", collision=True, cast_shadow=True))
        entities.append(box(ground, f"{side} bridge pier", [x * 2.45, -14.3, -.17],
                            [.8, .95, .96], "YardConcrete", collision=True, cast_shadow=True))
        for index, (y, z) in enumerate(((-7.3, .075), (-9.8, .298), (-12.2, .427),
                                       (-16.8, .427), (-19.4, .284), (-21.7, .079))):
            entities.append(box(ground, f"{side} approach marker {index + 1}", [x * 2.37, y, z + .01],
                                [.14, .25, .02], "Arm"))

    static_objects = (
        # Leave room for the right feet along the service-step approach.
        ("Receiving container", (-2.6, -4.7, .86), (2.8, 2.7, 1.72), "YardWood"),
        ("Spare parts crate", (3.75, -7.1, .53), (2.15, 1.45, 1.06), "YardWood"),
        ("Dispatch barricade", (2.65, -23.4, .44), (1.20, 2.55, .88), "Arm"),
        ("Service bench", (-7.00, -26., .41), (1.0, 1.6, .82), "YardWood"),
        ("Dispatch crate", (-4.7, -25.3, .31), (.80, .72, .62), "YardWood"),
        ("Dock bumper", (0., -30.6, .31), (4.4, .48, .62), "YardSteel"),
        ("West fence", (-8.35, -13.5, .45), (.3, 40., .9), "YardSteel"),
        ("East fence", (8.35, -13.5, .45), (.3, 40., .9), "YardSteel"),
    )
    for name, center, size, material in static_objects:
        entities.append(box(ground, name, center, size, material, collision=True, cast_shadow=True))

    entities.append(cargo_crate(ground, "Training crate", CLIMB_CRATE_CENTER, size=CLIMB_CRATE_SIZE, mass=3.))
    for name, center in STAGING_CRATES:
        entities.append(cargo_crate(ground, name, center))


def cargo_crate(ground, name, center, *, size=(.66, .64, .62), mass=1.):
    width, length, height = size
    inertia = [mass * (a*a + b*b) / 12 for a, b in ((length, height), (width, height), (width, length))]
    crate = box(ground, name, center, (width, length, height), "YardWood", collision=True, cast_shadow=True)
    crate["components"].append({
        "source_id": f"{crate['uuid']}-FEMRigidBodyComponent",
        "type": "FEMRigidBodyComponent",
        "data": {"mass": mass, "inertia_diagonal": inertia},
    })
    return crate


def course_ball(ground, name, center, radius, mass, material):
    diameter = 2 * radius
    ball = box(ground, name, center, (diameter,) * 3, material, collision=True, cast_shadow=True)
    component(ball, "MeshComponent")["mesh"] = {
        "uuid": "00000000-0000-0000-0003-000000000002", "name": "Sphere", "type": "uuid", "kind": "tc_mesh",
    }
    component(ball, "ColliderComponent")["collider_type"] = "Sphere"
    ball["components"].append({
        "source_id": f"{ball['uuid']}-body", "type": "FEMRigidBodyComponent",
        "data": {"mass": mass, "inertia_diagonal": [.4 * mass * radius**2] * 3,
                 "linear_damping": 0., "angular_damping": 0.},
    })
    return ball


def roller_lane(entities, ground, side, y, *, trigger_distance=2.8, setback=0.):
    label = f"Roller {abs(int(y))}"
    entities.append(box(ground, label + " tray", (side * (6. + setback), y, .65), (2., 2.2, .30),
                        "YardSteel", collision=True, cast_shadow=True))
    chute = ramp(ground, label + " chute", 5. + setback, 2. + setback, .8, 0., 2.2, "YardSteel", cast_shadow=True)
    # Turn the longitudinal ramp across the route. Rotate its surface-normal offset too.
    from termin.geombase import Quat, Vec3
    rot = Quat.from_axis_angle(Vec3.unit_z(), -side * math.pi / 2)
    surface = chute["pose"]
    center = rot.rotate(Vec3(*surface["position"]))
    surface["position"] = [center.x, y + center.y, center.z]
    orient = rot * Quat(*surface["rotation"])
    surface["rotation"] = [orient.x, orient.y, orient.z, orient.w]
    entities.append(chute)
    for edge in (-1., 1.):
        entities.append(box(ground, f"{label} lip {edge}", (side * (6. + setback), y + edge, .99),
                            (2., .12, .38), "Arm", collision=True))
    entities.append(box(ground, label + " catcher", (-side * (5.9 + setback), y, .64), (.24, 3.2, 1.28),
                        "YardSteel", collision=True, cast_shadow=True))
    for x in (-1.6, 1.6):
        entities.append(box(ground, f"{label} wait line {x}", (x, y + round(trigger_distance - .1, 2), .009),
                            (1.25, .16, .014), "Arm"))
    ball = course_ball(ground, label, (side * (6. + setback), y, 1.47), .66, 12., "Arm")
    cap = box(ground, label + " marking", (0., 0., .62), (.52, .43, .14), "Joint")
    component(cap, "MeshComponent")["mesh"] = component(ball, "MeshComponent")["mesh"]
    ball["children"] = [cap]
    ball["components"].append({"source_id": label + "-feed", "type": "CourseBallFeeder",
                               "data": {"enabled": True, "fixed_update_priority": -10.}})
    if trigger_distance != 2.8:
        component(ball, "CourseBallFeeder")["trigger_distance"] = trigger_distance
    entities.append(ball)


def pendulum_gate(entities, ground, side, y):
    label = f"Pendulum {abs(int(y))}"
    length, radius = 4.3, .84
    angle = side * math.radians(58.)
    anchor_x = side * 3.65
    anchor_z = GANTRY_DECK + 1.16 + length
    anchor = (anchor_x, y, anchor_z)
    center = (anchor_x - length * math.sin(angle), y, anchor_z - length * math.cos(angle))
    bob = course_ball(ground, label, center, radius, 96., "Arm")
    bob["pose"]["rotation"] = [0., math.sin(angle/2), 0., math.cos(angle/2)]
    bob["children"] = [box(ground, label + " rod", (0., 0., length/2), (.10, .10, length),
                           "Leg", collision=True, cast_shadow=True)]
    entities.append(bob)
    post_x = side * 5.1
    entities.append(box(ground, label + " tower", (post_x, y + 1.65, (anchor_z - 1.)/2),
                        (.42, .65, anchor_z + 1.), "YardSteel", collision=True, cast_shadow=True))
    entities.append(box(ground, label + " cantilever", ((post_x + anchor_x)/2, y + 1.65, anchor_z),
                        (abs(post_x - anchor_x) + .42, .48, .32), "YardSteel", cast_shadow=True))
    bearing = box(ground, label + " axle", anchor, (.24, 3.4, .24), "Joint", cast_shadow=True)
    bearing["components"].append({
        "source_id": label + "-hinge", "type": "FEMFixedJointComponent",
        "data": {"body_entity_name": label, "joint_axis_in_body": [0., 1., 0.], "damping": 0.},
    })
    entities.append(bearing)


def build_obstacle_course(scene, ground):
    entities = scene["entities"]
    entities.remove(ground)
    surfaces = []

    def platform(name, center, size, material):
        surfaces.append(box(ground, name, center, size, material, collision=True, cast_shadow=True))

    platform("Slalom floor", (0., -11., -.3), (12., 32., .6), "YardConcrete")
    platform("Channel bed", (0., -30., -1.05), (12., 6., .3), "Ground")
    platform("Feeder hall", (0., -46., -.3), (15., 26., .6), "YardConcrete")
    platform("Gantry pit", (0., -70., -1.6), (17., 22., .5), "Ground")
    platform("Gantry bridge", (0., -70., GANTRY_DECK - .15), (GANTRY_WIDTH, 22., .3), "YardSteel")
    platform("Finish apron", (0., -87., -.3), (12., 12., .6), "YardConcrete")
    surfaces.extend([ramp(ground, "Gantry approach", -55., -59., 0., GANTRY_DECK, GANTRY_WIDTH, "YardSteel"),
                     ramp(ground, "Gantry exit", -81., -85., GANTRY_DECK, 0., GANTRY_WIDTH, "YardSteel")])
    for side, y in ROLLER_LANES:
        roller_lane(entities, ground, side, y)
    for side, y in PENDULUM_GATES:
        pendulum_gate(entities, ground, side, y)
        for dx in (-.38, .38):
            entities.append(box(ground, f"Gate {y} guide {dx}", (-side * 1.65 + dx, y, GANTRY_DECK + .01),
                                (.14, 2.6, .015), "Arm"))

    for number, (x, y) in enumerate(((-2.95, -5.), (2.95, -12.)), 1):
        # Alternating barriers extend from the edge of the floor to its centre.
        entities.append(box(ground, f"Slalom barrier {number}", (x, y, .43),
                            (6.1, .52, .86), "YardSteel", collision=True, cast_shadow=True))
        for stripe in range(-2, 3):
            entities.append(box(ground, f"Barrier {number} stripe {stripe}", (x + stripe, y, .87),
                                (.34, .52, .02), "Arm"))

    platform("Timber step", (0., -20., .07), (12., 4., .14), "YardWood")
    surfaces.append(ramp(ground, "Beam approach", -24., -27., 0., .30, 5., "YardSteel"))
    for side, x in (("Left", -1.4), ("Right", 1.4)):
        platform(f"{side} balance beam", (x, -30., .15), (1.8, 6., .30), "YardWood")
        entities.append(box(ground, f"{side} beam edge", (x * .40, -30., .304),
                            (.08, 6., .008), "Arm"))
    surfaces.append(ramp(ground, "Beam descent", -33., -36., .30, 0., 5., "YardSteel"))
    entities.append({"name": "Walkable Terrain", "uuid": "f92714d7-a28a-4812-92e4-f0c98e890f72",
                     "pose": {"position": [0., 0., 0.], "rotation": [0., 0., 0., 1.]},
                     "components": [], "children": surfaces})

    # Paint the driven line up to the channel. The two beams then mark the crossing.
    points = [(0., 0.), *COURSE_WAYPOINTS[:6]]
    for section, (start, end) in enumerate(zip(points, points[1:])):
        delta = np.subtract(end, start)
        count = math.ceil(np.linalg.norm(delta) / .95)
        for dash in range(count):
            x, y = start + delta * ((dash + .5) / count)
            z = .14 if -22. < y < -18. else 0.
            marker = box(ground, f"Course line {section}-{dash}", (x, y, z + .009),
                         (.13, .45, .012), "Arm")
            yaw = math.atan2(delta[0], -delta[1])
            marker["pose"]["rotation"] = [0., 0., math.sin(yaw/2), math.cos(yaw/2)]
            entities.append(marker)
    entities.append(cargo_crate(ground, "Loose finish crate", (.96, -37.3, .31)))
    entities.append(box(ground, "Delivery pad", (0., COURSE_DOCK_Y, .008), (4., 3., .016), "Leg"))
    for row in range(2):
        for col in range(8):
            if (row + col) % 2 == 0:
                entities.append(box(ground, f"Finish stripe {row}-{col}",
                                    ((col - 3.5) * .5, COURSE_DOCK_Y + 1.24 - row * .5, .020),
                                    (.5, .5, .008), "Body"))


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
            rotator["coordinate"][0] = 0.
            entity["pose"]["rotation"] = [0., 0., 0., 1.]
        if any(c["type"] == "FEMJointServoComponent" for c in entity["components"]):
            servo = component(entity, "FEMJointServoComponent")
            servo["position_control_enabled"] = False
        for child in entity.get("children", []):
            prepare(child)

    prepare(body)


def check(package, route, pace, recovery_pose=None):
    from termin.player.headless import HeadlessRuntime

    if route == "course-impact":
        generator = next(e for e in package["scene"]["entities"] if e["name"] == "Spider Generator")
        start = generator["children"][0]["pose"]["position"]
        start[:2] = [-2.22, PENDULUM_GATES[0][1]]
        start[2] += GANTRY_DECK
    if route == "steering":
        # Cross the +180/-180 seam while checking the left steering stop.
        generator = next(e for e in package["scene"]["entities"] if e["name"] == "Spider Generator")
        half_yaw = math.radians(175.) / 2
        generator["children"][0]["pose"]["rotation"] = [0., 0., math.sin(half_yaw), math.cos(half_yaw)]
    if route in ("yard-crates", "yard-step", "yard-climb", "yard-climb-release", "yard-push"):
        generator = next(entity for entity in package["scene"]["entities"] if entity["name"] == "Spider Generator")
        # Start each comparison at the same distance from the training crate.
        approach = [CLIMB_CRATE_CENTER[0], CLIMB_CRATE_CENTER[1] + CLIMB_CRATE_SIZE[1]/2 + 1.6]
        starts = {"yard-crates": [4.25, -.5], "yard-step": [SERVICE_STEP_CENTER[0], -4.7]}
        generator["children"][0]["pose"]["position"][:2] = starts.get(route, approach)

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
    if recovery_pose == "back":
        from termin.physics_fem import FEMRigidBodyComponent

        velocity = body.get_component(FEMRigidBodyComponent).velocity_local
        speed = math.hypot(velocity.lin.x, velocity.lin.y, velocity.lin.z)
        spin = math.hypot(velocity.ang.x, velocity.ang.y, velocity.ang.z)
        if pose[2, 2] > -.85 or speed > .05 or spin > .10:
            raise RuntimeError(f"back: robot did not settle on its back (up {pose[2, 2]:.2f}, "
                               f"speed {speed:.2f} m/s, spin {spin:.2f} rad/s)")
    event = SimpleNamespace(action=Action.PRESS.value, key=Key.R.value, handled=False)
    controller.on_key(event)
    assert event.handled
    time_of_command = controller.elapsed
    feet = [runtime.scene.find_entity_by_name(f"{label} Foot Contact") for label in LEG_LABELS]
    minimum_supports = len(feet) if recovery_pose == "back" else 5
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
                           for x, y, z in tips) >= minimum_supports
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


def check_steering(runtime, controller, body):
    from types import SimpleNamespace
    from termin.base import Action, Key

    marker = runtime.scene.find_entity_by_name("Target heading")

    def yaw(entity):
        matrix = np.asarray(entity.model_matrix()).reshape(4, 4)
        return math.atan2(-matrix[0, 1], matrix[1, 1])

    def steer(key, action=Action.PRESS):
        event = SimpleNamespace(action=action.value, key=key.value, handled=False)
        controller.on_key(event)
        if not event.handled:
            raise RuntimeError(f"Steering key {key} was ignored")

    def step(count):
        for _ in range(count):
            runtime.step(.001)

    step(250)
    start = yaw(body)
    steer(Key.A)
    step(850)
    target = controller.heading
    if abs(math.degrees(wrap(target - start)) - 5.) > .2:
        raise RuntimeError("The initial five-degree command was lost while settling")
    for key, sign in ((Key.A, 1), (Key.D, -1)):
        for _ in range(15):
            steer(key)
        step(10)
        before_hold = yaw(body)
        for _ in range(30):
            steer(key, Action.REPEAT)
            step(40)
            lead = math.degrees(wrap(yaw(marker) - yaw(body)))
            if not marker.visible or not 23. < sign * lead < 25.3:
                raise RuntimeError(f"Heading arrow exceeded or failed to reach the steering stop: {lead:.1f}")
            if abs(wrap(yaw(marker) - controller.heading)) > .001:
                raise RuntimeError("Heading arrow diverged from the commanded orientation")
        if sign * wrap(yaw(body) - before_hold) < math.radians(5.):
            raise RuntimeError("The body did not keep turning while the arrow was at the stop")
    step(6000)
    error = math.degrees(wrap(controller.heading - yaw(body)))
    if controller.status != "Parked" or abs(error) > 3.:
        raise RuntimeError(f"Spider did not finish its turn: {controller.status}, error {error:.1f} degrees")
    print(f"steering: target {math.degrees(controller.heading):.1f} degrees, body {math.degrees(yaw(body)):.1f}")


def check_staging_crates(runtime, world, controller, pace):
    from termin.physics_fem import FEMRigidBodyComponent

    crates = {}
    for name, center in STAGING_CRATES:
        crate = runtime.scene.find_entity_by_name(name)
        rigid = crate.get_component(FEMRigidBodyComponent)
        if rigid is None or not rigid.initialized:
            raise RuntimeError(f"{name}: dynamic body did not initialize")
        crates[name] = (crate, rigid, center)

    for _ in range(2500):
        runtime.step(.001)
    if not world.telemetry.initialized or controller.status != "Parked":
        raise RuntimeError(f"Staging area did not settle: {controller.status}")
    for name, (crate, rigid, center) in crates.items():
        xyz = position(crate)
        velocity = rigid.velocity_local.lin
        if np.linalg.norm(xyz - center) > .02 or math.hypot(velocity.x, velocity.y, velocity.z) > .02:
            raise RuntimeError(f"{name}: did not settle at its staging position; position {xyz.round(3)}")

    name = "Staging crate 2"
    crate, _, _ = crates[name]
    initial_y = position(crate)[1]
    controller.speed = pace
    for _ in range(12000):
        runtime.step(.001)
        if not world.telemetry.initialized or controller.status in ("IK stalled", "Touchdown stalled", "Down"):
            raise RuntimeError(f"Staging push stopped: {controller.status}")
        distance = initial_y - position(crate)[1]
        if controller.status == "Walking" and distance >= .15:
            print(f"yard-crates: all three crates settled; {name} pushed {distance:.2f} m")
            return
    raise RuntimeError(f"Staging crate push moved {distance:.2f} m; expected at least 0.15 m")


def check_service_step(runtime, body, world, controller, pace):
    scene = runtime.scene
    feet = {label: scene.find_entity_by_name(f"{label} Foot Contact") for label in LEG_LABELS}
    center_x, center_y, center_z = SERVICE_STEP_CENTER
    width, length, height = SERVICE_STEP_SIZE
    top = center_z + height / 2
    exit_y = center_y - length / 2
    if not np.allclose([controller.ground_height(center_x, center_y),
                        controller.ground_height(center_x, exit_y - .5)], [top, 0.], atol=.001):
        raise RuntimeError("The service-step collision surfaces did not load")

    stood_on_step = set()
    reached_apron = set()
    # Allow for deliberate vertical transfers at the taller step.
    for _ in range(800):  # 40 simulated seconds
        for _ in range(50):
            runtime.step(.001)
        if not world.telemetry.initialized or controller.status in ("IK stalled", "Touchdown stalled", "Down"):
            raise RuntimeError(f"yard-step: {controller.status} at {position(body).round(3)}")
        if controller.status == "Parked":
            controller.speed = pace
        for label, foot in feet.items():
            x, y, z = position(foot)
            sole = z - controller._tip_radius
            if (abs(x - center_x) < width / 2 and abs(y - center_y) < length / 2
                    and abs(sole - top) < .02):
                stood_on_step.add(label)
            if label in stood_on_step and y < exit_y - controller._tip_radius and abs(sole) < .02:
                reached_apron.add(label)
        upright = np.asarray(body.model_matrix()).reshape(4, 4)[2, 2] > .94
        if (reached_apron == feet.keys() and position(body)[1] < exit_y - 1.65
                and controller.status == "Walking" and upright):
            print(f"yard-step: all six feet climbed {height:.2f} m and descended; continued to y={position(body)[1]:.2f} m")
            return
    raise RuntimeError(f"yard-step: did not clear the step at y={position(body)[1]:.2f} m; "
                       f"missing descents: {sorted(feet.keys() - reached_apron)}")


def check_training_crate(runtime, body, controller, *, climbing, from_start=False, early_release=False):
    from types import SimpleNamespace
    from termin.base import Action, Key
    from termin.colliders.collider_component import ColliderComponent
    from termin.collision import CollisionWorld

    def key(code, action):
        event = SimpleNamespace(key=code.value, action=action.value, handled=False)
        controller.on_key(event)
        if not event.handled:
            raise RuntimeError(f"Controller ignored {code.name} {action.name}")

    scene = runtime.scene
    crate = scene.find_entity_by_name("Training crate")
    lid = crate.get_component(ColliderComponent).attached_collider
    contacts = CollisionWorld.from_scene(scene)
    feet = {foot.get_component(ColliderComponent).attached_collider: i for i, foot in enumerate(controller._feet)}

    def lid_contacts():
        pose = np.asarray(crate.model_matrix()).reshape(4, 4)
        up = pose[:3, 2] / np.linalg.norm(pose[:3, 2])
        touching = set()
        for patch in contacts.detect_contacts():
            a, b = patch.collider_a, patch.collider_b
            normal = np.asarray(tuple(patch.normal_world))
            if a == lid and b in feet and normal @ up > .85:
                touching.add(feet[b])
            elif b == lid and a in feet and -normal @ up > .85:
                touching.add(feet[a])
        return touching

    for _ in range(1200):
        runtime.step(.001)
    if from_start:
        # Use the saved player spawn. Turn towards the crate and walk up to its near corner.
        direction = position(crate)[:2] - position(body)[:2]
        heading = math.atan2(direction[0], -direction[1])
        for _ in range(500):
            error = wrap(heading - controller.heading)
            if abs(error) <= math.radians(2.55):
                break
            key(Key.D if error < 0. else Key.A, Action.PRESS)
            for _ in range(80):
                runtime.step(.001)
        else:
            raise RuntimeError("Could not turn towards the training crate from spawn")
        for _ in range(1200):
            runtime.step(.001)
        key(Key.W, Action.PRESS)
        key(Key.W, Action.PRESS)
        for _ in range(4000):
            runtime.step(.001)
    initial = position(crate)
    initial_z = position(body)[2]
    if climbing:
        key(Key.C, Action.PRESS)
    if not from_start:
        if climbing:
            for _ in range(1000):
                runtime.step(.001)
            if controller.status != "Parked":
                raise RuntimeError("C alone started a gait transfer")
        key(Key.W, Action.PRESS)
        key(Key.W, Action.PRESS)
    seen = set()
    parked_on_lid = False
    released = False
    crossing_start = None
    walking_contacts = set()
    front_plants = set()
    for _ in range(2300):
        for _ in range(40):
            runtime.step(.001)
        delta = np.linalg.norm(position(crate)[:2] - initial[:2])
        if not climbing and delta >= .10:
            print(f"yard-push: walking pushed the training crate {delta:.2f} m")
            return
        if controller.status in ("IK stalled", "Touchdown stalled", "Down", "Physics unavailable"):
            raise RuntimeError(f"Training crate: {controller.status} at {position(body).round(2)}, "
                               f"contacted feet {sorted(seen)}, crate moved {delta:.3f} m")
        if not climbing:
            continue
        top = position(crate)[2] + CLIMB_CRATE_SIZE[2] / 2
        touching = lid_contacts()
        seen.update(touching)
        if early_release:
            for i in (touching & {0, 1}) - front_plants:
                if controller._foot_supports[i] != lid:
                    continue
                pose = np.asarray(body.model_matrix()).reshape(4, 4)
                xy = ((position(controller._feet[i]) - pose[:3, 3]) @ pose[:3, :3])[:2]
                home = controller._home_feet[i]
                if abs(xy[0]) > abs(home[0]) + controller._tip_radius or xy[1] >= home[1]:
                    raise RuntimeError(f"Front foot {i} planted outboard or short: {xy.round(2)}, home {home.round(2)}")
                front_plants.add(i)
            if not released and touching == {0, 1}:
                key(Key.C, Action.RELEASE)
                released = True
            elif released:
                pose = np.asarray(crate.model_matrix()).reshape(4, 4)
                up = pose[:3, 2]
                soles = np.stack([position(foot) for foot in controller._feet])
                above_lid = np.all((soles - pose[:3, 3]) @ up >= CLIMB_CRATE_SIZE[2] / 2 - .02)
                if above_lid and len(touching) >= 3:
                    # In walking gait each tripod swings in turn. Require real lid
                    # contact by both tripods while the trunk travels over the lid.
                    local = (position(body) - pose[:3, 3]) @ pose[:3, :3]
                    if crossing_start is None:
                        crossing_start = local
                    walking_contacts.update(touching)
                    travel = np.linalg.norm(local[:2] - crossing_start[:2])
                    if travel >= .25 and walking_contacts == set(feet.values()) and front_plants == {0, 1}:
                        print(f"Released C on the two front contacts; walked {travel:.2f} m on the lid "
                              "in tripod gait with contacts from all six feet")
                        return
                elif not above_lid:
                    crossing_start = None
                    walking_contacts.clear()
            continue
        if (not parked_on_lid and not released and len(seen) == len(feet)
                and all(position(foot)[2] >= top - .02 for foot in controller._feet)
                and position(body)[2] > initial_z + .75 * CLIMB_CRATE_SIZE[2]):
            key(Key.C, Action.RELEASE)
            key(Key.SPACE, Action.PRESS)
            released = True
        if released and controller.status == "Parked":
            for _ in range(1000):
                runtime.step(.001)
            soles = np.array([position(foot)[2] - controller._tip_radius for foot in controller._feet])
            if (np.max(np.abs(soles - top)) > .05 or controller.status != "Parked"
                    or np.asarray(body.model_matrix()).reshape(4, 4)[2, 2] < .95):
                raise RuntimeError(f"Stance after releasing C: {controller.status}, soles {soles.round(2)}, lid {top:.2f}")
            rise = position(body)[2] - initial_z
            if from_start:
                held = lid_contacts()
                if held != set(feet.values()):
                    raise RuntimeError(f"Parked without all six feet in contact with the lid: {held}")
                print(f"yard-climb-from-start: all six feet contacted the lid, body rose {rise:.2f} m "
                      "and parked on top")
                return
            key(Key.C, Action.PRESS)
            key(Key.W, Action.PRESS)
            key(Key.W, Action.PRESS)
            parked_on_lid = True
            released = False
        if parked_on_lid:
            edge = position(crate)[1] - CLIMB_CRATE_SIZE[1] / 2
            tips = np.stack([position(foot) for foot in controller._feet])
            if np.all(tips[:, 1] < edge) and np.all(abs(tips[:, 2] - controller._tip_radius) < .04):
                key(Key.C, Action.RELEASE)
                key(Key.SPACE, Action.PRESS)
                for _ in range(1800):
                    runtime.step(.001)
                if controller.status != "Parked" or abs(position(body)[2] - initial_z) > .12:
                    raise RuntimeError("The spider did not regain its stance beyond the crate")
                print(f"yard-climb: six feet contacted the {CLIMB_CRATE_SIZE[2]:.2f} m lid, "
                      f"body rose {rise:.2f} m, parked on top and climbed down the far side")
                return
    raise RuntimeError(f"Training crate check timed out, contacted feet {sorted(seen)}, crate moved {delta:.3f} m")


def spider_climb_scene(*, standing=False):
    """Put the two independent race articulations on the same flat approach."""
    package = json.loads((ROOT / "Scenes/SpiderRace.scene").read_text())
    entities = package["scene"]["entities"]
    keep = {"Spider Generator", "Computer Spider", "FEM Physics World", "Walkable Terrain",
            "Main Camera", "Directional Key Light", "Target heading"}
    entities[:] = [e for e in entities if e["name"] in keep]
    player = next(e for e in entities if e["name"] == "Spider Generator")
    other = next(e for e in entities if e["name"] == "Computer Spider")
    player["children"][0]["pose"]["position"][:2] = [0., 0.]
    body = other["children"][0]
    body["pose"]["position"][:2] = [0., -3.6]
    body["pose"]["rotation"] = [0., 0., math.sin(math.pi / 4), math.cos(math.pi / 4)]
    if not standing:
        # A prone, passive spider settles freely under gravity on spread legs.
        other["components"] = [c for c in other["components"] if c["type"] != "SpiderCargoComponent"]
        body["pose"]["position"][2] = .7
        pending = [body]
        while pending:
            part = pending.pop()
            pending.extend(part.get("children", ()))
            for entry in part["components"]:
                if entry["type"] == "FEMJointServoComponent":
                    entry["data"].update(position_control_enabled=False, velocity_gain=4.)
            if part["name"].endswith(("Hip Pitch", "Knee Pitch")):
                angle = 0.
                if part["name"].endswith("Hip Pitch"):
                    angle = -80. if "Right" in part["name"] else 80.
                component(part, "RotatorComponent")["coordinate"][0] = angle
                half = math.radians(angle) / 2
                part["pose"]["rotation"] = [0., math.sin(half), 0., math.cos(half)]
    return package


def check_spider_climb(runtime, controller):
    from types import SimpleNamespace
    from termin.base import Action, Key
    from termin.colliders.collider_component import ColliderComponent
    from termin.collision import CollisionWorld
    from Scripts.spider_leg_kinematics import robot_parts

    parts = robot_parts(runtime.scene.find_entity_by_name("Computer Spider"))
    other = {cc.attached_collider: name for name, part in parts.items()
             if (cc := part.get_component(ColliderComponent)) is not None}
    tips = {foot.get_component(ColliderComponent).attached_collider for foot in controller._feet}
    collision = CollisionWorld.from_scene(runtime.scene)
    for _ in range(6000):
        runtime.step(.001)
    initial_z = position(controller._body)[2]
    for key in (Key.C, Key.W, Key.W):
        controller.on_key(SimpleNamespace(key=key.value, action=Action.PRESS.value, handled=False))
    seen = set()
    peak = initial_z
    for _ in range(5000):
        for _ in range(40):
            runtime.step(.001)
        for patch in collision.detect_contacts():
            a, b = patch.collider_a, patch.collider_b
            if a in tips and b in other and patch.normal_world.z < -.35:
                seen.add(other[b])
            if b in tips and a in other and patch.normal_world.z > .35:
                seen.add(other[a])
        p = position(controller._body)
        peak = max(peak, p[2])
        dy = position(parts["Spider Body"])[1] - p[1]
        if dy > 2.5 and controller.status == "Walking":
            if "Spider Body" not in seen or len(seen) < 3 or peak - initial_z < .2:
                raise RuntimeError(f"Passed without climbing the second spider: {sorted(seen)}")
            print(f"Crossed a free spider on course, contacted {len(seen)} parts including its body; "
                  f"trunk rose {peak - initial_z:.2f} m")
            return
        if controller.status in ("Down", "IK stalled", "Touchdown stalled", "Physics unavailable"):
            break
    raise RuntimeError(f"Spider crossing: {controller.status}, progress relative to second body {dy:.2f} m, "
                       f"trunk rise {peak - initial_z:.2f} m, contacts {sorted(seen)}")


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
    if route.startswith("spider-climb"):
        return check_spider_climb(runtime, controller)
    if route == "recovery":
        return check_recovery(runtime, recovery_pose, body, world, controller)
    if route == "steering":
        return check_steering(runtime, controller, body)
    if route == "course-impact":
        for _ in range(2500):
            runtime.step(.001)
        x, y, z = position(body)
        if not world.telemetry.initialized or x >= -GANTRY_WIDTH/2 or z >= GANTRY_DECK:
            raise RuntimeError(f"Pendulum did not knock the spider off the bridge: {x:.2f}, {y:.2f}, {z:.2f}")
        print(f"course-impact: body at x={x:.2f}, z={z:.2f} after 2.5 s")
        return
    if route in ("yard-climb-from-start", "yard-climb-release-from-start"):
        return check_training_crate(runtime, body, controller, climbing=True, from_start=True,
                                    early_release=route == "yard-climb-release-from-start")
    if route == "yard-climb-release":
        return check_training_crate(runtime, body, controller, climbing=True, early_release=True)
    if route in ("yard-climb", "yard-push"):
        return check_training_crate(runtime, body, controller, climbing=route == "yard-climb")
    if route == "yard-crates":
        return check_staging_crates(runtime, world, controller, pace)
    if route == "yard-step":
        return check_service_step(runtime, body, world, controller, pace)
    waypoints = [(0., YARD_DOCK_Y if route == "yard" else DOCK_Y)]
    if route == "bypass":
        waypoints = [(5.7, -4.), (5.7, -15.5)] + waypoints
    elif route == "yard":
        waypoints = list(YARD_WAYPOINTS) + waypoints
        heights = [controller.ground_height(0., -14.3), controller.ground_height(5., -14.3)]
        if not np.allclose(heights, (BRIDGE_HEIGHT, -.65), atol=.001):
            raise RuntimeError(f"Incorrect bridge and trench heights: {heights}")
        bridge_crossed = False
    elif route == "course":
        waypoints = [*COURSE_WAYPOINTS, (0., COURSE_DOCK_Y)]
        gates = [(2.65, -5.), (-2.65, -12.), (0., -20.), (0., -30.), (0., -44.), (0., -52.), (1.65, -65.), (-1.65, -76.)]
        rollers = [scene.find_entity_by_name(f"Roller {abs(int(y))}") for _, y in ROLLER_LANES]
        crossed = set()
        pendulums = [scene.find_entity_by_name(f"Pendulum {abs(int(y))}") for _, y in PENDULUM_GATES]
        swing_samples = [[], []]
        checkpoint = 0
        feet = [scene.find_entity_by_name(f"{label} Foot Contact") for label in LEG_LABELS]
        beam_contacts = set()
        crate = scene.find_entity_by_name("Loose finish crate")
        crate_start = position(crate)[:2].copy()
    target = np.array(waypoints.pop(0))
    for index in range(300_000 if route == "course" else 180_000):
        pose = np.asarray(body.model_matrix()).reshape(4, 4)
        offset = target - pose[:2, 3]
        distance = np.linalg.norm(offset)
        if waypoints and distance < .9:
            target = np.array(waypoints.pop(0))
        elif controller.status not in ("Settling", "Down", "Getting up"):
            heading = math.atan2(offset[0], -offset[1])
            yaw = math.atan2(pose[1, 0], pose[0, 0])
            controller.heading = heading if distance > .6 else controller._yaw
            approach_pace = min(pace, .35 * distance) if route in ("yard", "course") and not waypoints else pace
            controller.speed = approach_pace * max(0., math.cos(wrap(heading-yaw)))**2 if distance > .6 else 0.
            if route == "course":
                # Pause at the mouth of each chute until the ball clears the feet.
                for (side, lane_y), ball in zip(ROLLER_LANES, rollers):
                    if 0. < pose[1, 3] - lane_y < 2.7 and side * position(ball)[0] > -2.5:
                        controller.speed = 0.
        runtime.step(.001)
        if not world.telemetry.initialized:
            raise RuntimeError(f"Native physics stopped at step {index+1}")
        if route == "yard" and abs(pose[0, 3]) < 2. and -15.6 < pose[1, 3] < -13. and pose[2, 3] > 1.65:
            bridge_crossed = True
        if route == "course" and index % 20 == 0:
            x, y = pose[:2, 3]
            for lane, ((side, lane_y), ball) in enumerate(zip(ROLLER_LANES, rollers)):
                if abs(y - lane_y) < 5.2 and side * position(ball)[0] < -1.:
                    crossed.add(lane)
            for gate, ((_, gate_y), bob) in enumerate(zip(PENDULUM_GATES, pendulums)):
                if abs(y - gate_y) < 2.:
                    swing_samples[gate].append(position(bob)[0])
            if checkpoint < len(gates):
                gx, gy = gates[checkpoint]
                if abs(x - gx) < 1.2 and abs(y - gy) < .3:
                    checkpoint += 1
            if -32. < y < -28.:
                for leg, foot in enumerate(feet):
                    fx, fy, fz = position(foot)
                    if (.5 < abs(fx) < 2.3 and -33. < fy < -27.
                            and abs(fz - controller._tip_radius - .30) < .02):
                        beam_contacts.add(leg)
        if controller.status == "Delivered":
            if route == "course":
                swings = [np.ptp(samples) if samples else 0. for samples in swing_samples]
                if len(crossed) != len(rollers) or min(swings) < 2.:
                    raise RuntimeError(f"Inactive hazards: rollers {crossed}, pendulum spans {swings}")
                print(f"Both rollers crossed; pendulum spans near player: {np.round(swings, 2)} m")
                pushed = np.linalg.norm(position(crate)[:2] - crate_start)
                if pushed < .15:
                    raise RuntimeError(f"Finish crate moved only {pushed:.2f} m")
                print(f"Finish crate pushed {pushed:.2f} m")
            if route == "course" and (checkpoint != len(gates) or len(beam_contacts) != len(feet)):
                raise RuntimeError(f"Missed course obstacles: {checkpoint}/{len(gates)} checkpoints, "
                                   f"{len(beam_contacts)}/6 feet on beams")
            if route == "yard" and not bridge_crossed:
                raise RuntimeError("The robot did not cross the bridge")
            print(f"{route}: {controller.elapsed:.2f} s, base {pose[:3, 3].round(2)}")
            return
        if controller.status in ("IK stalled", "Touchdown stalled", "Down"):
            break
    raise RuntimeError(f"{route}: {controller.status}, t={controller.elapsed:.2f}, base {pose[:3, 3].round(2)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", choices=("direct", "bypass", "recovery", "course", "course-impact", "steering", "spider-climb", "spider-climb-standing", *YARD_CHECKS))
    parser.add_argument("--pace", type=float, help="Target speed in m/s for a route check")
    scene_kind = parser.add_mutually_exclusive_group()
    scene_kind.add_argument("--side-trial", action="store_true")
    scene_kind.add_argument("--yard", action="store_true")
    scene_kind.add_argument("--course", action="store_true")
    parser.add_argument("--recovery-pose", choices=RECOVERY_TILTS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.pace is not None and (args.check not in ("direct", "bypass", "course", "yard", "yard-step") or not 0. < args.pace <= MAX_SPEED):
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
    elif args.check in ("spider-climb", "spider-climb-standing"):
        check(spider_climb_scene(standing=args.check.endswith("-standing")), args.check, 0.)
    elif args.check in ("yard-climb-from-start", "yard-climb-release-from-start"):
        check(json.loads((ROOT / "Scenes/CargoYard.scene").read_text()), args.check, 0.)
    elif args.check:
        default_pace = {"course": .45, "yard": .35, "yard-crates": .30, "yard-step": .35}.get(args.check, .20)
        check(cargo_scene(yard=args.check in YARD_CHECKS, course=args.check in ("course", "course-impact", "steering")), args.check,
              args.pace if args.pace is not None else default_pace)
    else:
        recovery_pose = (args.recovery_pose or "right") if args.side_trial else None
        package = cargo_scene(recovery_pose, yard=args.yard, course=args.course)
        if args.course:
            name = "ObstacleCourse.scene"
        elif args.yard:
            name = "CargoYard.scene"
        elif recovery_pose == "back":
            name = "CargoBackTrial.scene"
        elif recovery_pose:
            name = "CargoSideTrial.scene"
        else:
            name = "CargoRun.scene"
        output = args.output or ROOT / "Scenes" / name
        output.write_text(json.dumps(package, indent=2) + "\n")
        print(output)


if __name__ == "__main__":
    main()
