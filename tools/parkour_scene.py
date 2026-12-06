"""Build the playable height course and drive each lane with the normal player controls."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import uuid

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cargo_scene import ROOT, box, component, ramp
from climb_trials import Action, ColliderComponent, CollisionWorld, GAIT_STALLED, HeadlessRuntime, Key
from climb_trials import key, position, upper_contacts
from termin.geombase import Quat, Vec3


SCENE = ROOT / "Scenes/Parkour.scene"
WIDTH = 7.6
DECK = 5.2
DESCENT = 5.
FRONTS = (-4.8, -21., -37.2)
LANES = {"left": (6.6, (.30, .65, 1.00)), "right": (-6.6, (.50, .80, 1.20))}


@dataclass(frozen=True)
class Platform:
    name: str
    x: float
    front: float
    height: float
    width: float = WIDTH
    depth: float = DECK
    descent: float = DESCENT


def stations(lane):
    if lane == "links":
        return (Platform("First island", 6.6, -53., .35, 5.2, 4.5, 0.),
                Platform("Middle island", 6.0, -57.75, .65, 4.8, 4.2, 0.),
                Platform("Last island", 6.9, -62.30, 1., 5., 4.8))
    x, heights = LANES[lane]
    return [Platform(f"Ledge {round(h*100)} cm", x, front, h) for front, h in zip(FRONTS, heights)]


def make_scene():
    package = json.loads((ROOT / "Scenes/CargoYard.scene").read_text())
    scene = package["scene"]
    scene["uuid"] = str(uuid.uuid5(uuid.NAMESPACE_URL, "termin-spider-control/Parkour"))
    named = {e["name"]: e for e in scene["entities"]}
    terrain = named["Walkable Terrain"]
    template = next(e for e in terrain["children"] if e["name"] == "Receiving apron")
    surfaces = [box(template, "Parkour floor", (0., -36., -.25), (34., 91., .5),
                    "YardConcrete", collision=True)]
    terrain["children"] = surfaces
    entities = [named[k] for k in ("FEM Physics World", "Directional Key Light", "Main Camera",
                                   "Spider Generator", "Target heading", "Walkable Terrain")]
    scene["entities"] = entities
    start_x = LANES["left"][0]
    named["Spider Generator"]["children"][0]["pose"]["position"][0] = start_x
    named["Main Camera"]["pose"]["position"][0] = start_x
    component(named["Spider Generator"], "SpiderCargoComponent")["delivery_enabled"] = False
    edit_camera = package["editor"]["camera"]
    eye = Vec3(19., 11., 23.)
    aim = Vec3(0., -15., 0.) - eye
    facing = Quat.look_rotation(aim)
    edit_camera.update(position=list(eye), rotation=[facing.x, facing.y, facing.z, facing.w],
                       radius=float(np.linalg.norm(tuple(aim))))
    orbit = next(c for c in edit_camera["editor_entities"]["camera"] if c["type"] == "OrbitCameraController")
    orbit["data"]["radius"] = edit_camera["radius"]
    package["editor"]["expanded_entities"] = []

    for lane in (*LANES, "links"):
        for stage in stations(lane):
            name, x, front, height = stage.name, stage.x, stage.front, stage.height
            # The vertical face is an ordinary collider. Only the exit belongs to the terrain.
            platform = box(template, name, (x, front - stage.depth/2, height/2), (stage.width, stage.depth, height),
                           "YardWood" if lane == "right" else "YardSteel", collision=True, cast_shadow=True)
            entities.append(platform)
            if stage.descent:
                back = front - stage.depth
                slope = ramp(template, f"{name} descent", back, back - stage.descent,
                             height, 0., stage.width, "YardConcrete", cast_shadow=True)
                slope["pose"]["position"][0] = x
                surfaces.append(slope)
            accent = "Heading" if height <= 1. else "Amber"
            entities.append(box(template, f"{name} lip", (x, front - .09, height + .006),
                                (stage.width - .12, .13, .012), accent))
            label_y, label_z = (front - .65, height) if lane == "links" else (front + .7, 0.)
            label = box(template, f"{name} height marker", (x - np.sign(x)*(stage.width/2 - .8), label_y, label_z + .009),
                        (1.45, .72, .018), "Joint")
            label["components"].append({
                "source_id": f"{label['uuid']}-text", "type": "WorldTextComponent",
                "data": {"text": f"{round(height * 100)} cm", "size": .38, "orientation": 1,
                         "plane_normal": [0., 0., 1.], "text_up": [0., -1., 0.],
                         "local_offset": [0., 0., .013]},
            })
            entities.append(label)
    # Painted edge lines leave a clear central aisle and a route back on the outside.
    for lane, (x, _) in LANES.items():
        for side in (-1, 1):
            entities.append(box(template, f"{lane} lane edge {side}", (x + side*(WIDTH/2 + .25), -23., .004),
                                (.065, 53., .008), "Arm"))
    return package


def drive_lane(runtime, lane):
    scene = runtime.scene
    ctl = scene.find_entity_by_name("Spider Generator").get_python_component("SpiderCargoComponent")
    collision = CollisionWorld.from_scene(scene)
    toes = {ft.get_component(ColliderComponent).attached_collider: i for i, ft in enumerate(ctl._feet)}
    for _ in range(1200):
        runtime.step(.001)
    if ctl.status != "Parked":
        raise RuntimeError(f"Invalid start: {ctl.status}")
    base_z = position(ctl._body)[2]
    key(ctl, Key.W)
    key(ctl, Key.W)
    for stage in stations(lane):
        x, front, height = stage.x, stage.front, stage.height
        lid = scene.find_entity_by_name(stage.name).get_component(ColliderComponent).attached_collider
        held = released = climbed = False
        contacts = set()
        top_y = None
        for _ in range(5000):
            for _ in range(20):
                runtime.step(.001)
            if ctl.status in (*GAIT_STALLED, "Down", "Physics unavailable"):
                raise RuntimeError(f"{stage.name}: {ctl.status}, top contacts {sorted(contacts)}")
            body = position(ctl._body)
            feet = np.stack([position(ft) for ft in ctl._feet])
            if not held and body[1] < front + 3.6:
                key(ctl, Key.C)
                held = True
            touching = upper_contacts(collision, lid, toes, (0., 0., 1.))
            if held and not released and {0, 1} <= touching:
                key(ctl, Key.C, Action.RELEASE)
                released = True
            inside = (np.all(abs(feet[:, 0] - x) <= stage.width/2)
                      and np.all((feet[:, 1] <= front) & (feet[:, 1] >= front - stage.depth)))
            upright = np.asarray(ctl._body.model_matrix()).reshape(4, 4)[2, 2] > .90
            if released and inside and np.min(feet[:, 2]) >= height - .02 and upright and body[2]-base_z >= height-.16:
                top_y = body[1] if top_y is None else top_y
                contacts.update(touching)
                if not climbed and len(contacts) == 6 and top_y - body[1] >= .30:
                    climbed = True
                    print(f"{stage.name}: six feet, walked {top_y-body[1]:.2f} m on top", flush=True)
            else:
                top_y = None
                contacts.clear()
            if climbed and (not stage.descent or (max(feet[:, 1]) < front - stage.depth - stage.descent
                                                  and abs(body[2] - base_z) < .15)):
                break
        else:
            raise RuntimeError(f"{stage.name}: timed out at {position(ctl._body).round(2)}")
    key(ctl, Key.SPACE)
    for _ in range(2000):
        runtime.step(.001)
    if ctl.status != "Parked":
        raise RuntimeError(f"Finish: {ctl.status}")
    print(f"{lane} lane: descended to the floor and parked")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", choices=(*LANES, "links"), help="Drive the saved course at 0.30 m/s")
    args = parser.parse_args()
    if not args.check:
        SCENE.write_text(json.dumps(make_scene(), indent=2, ensure_ascii=False) + "\n")
        return
    cache = ROOT / ".termin"
    cache.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=cache) as tmp:
        path = SCENE
        if args.check != "left":
            # Move only the test spawn to the selected course entrance.
            package = json.loads(path.read_text())
            gen = next(e for e in package["scene"]["entities"] if e["name"] == "Spider Generator")
            start = stations(args.check)[0]
            gen["children"][0]["pose"]["position"][:2] = [start.x, start.front + 4.8]
            path = Path(tmp) / SCENE.name
            path.write_text(json.dumps(package))
        runtime = HeadlessRuntime(ROOT, path.relative_to(ROOT).as_posix())
        try:
            runtime.initialize()
            drive_lane(runtime, args.check)
        finally:
            runtime.shutdown()


if __name__ == "__main__":
    main()
