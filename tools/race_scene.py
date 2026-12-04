"""Generate and run the two-spider race with the native Termin player."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cargo_scene import ROOT, box, cargo_scene, component, configure_yard_view, ramp
from Scripts.SpiderRace import GATES, HALF_WIDTH, LANE

SCENE = "Scenes/SpiderRace.scene"


def new_id(name):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"termin-spider-race/{name}"))


def group(name, children=()):
    return {"name": name, "uuid": new_id(name), "components": [], "children": list(children),
            "pose": {"position": [0., 0., 0.], "rotation": [0., 0., 0., 1.]}}


def race_scene():
    package = cargo_scene()
    scene = package["scene"]
    scene["uuid"] = new_id("scene")
    named = {e["name"]: e for e in scene["entities"]}
    ground = named["Static Ground"]
    player = named["Spider Generator"]
    camera = named["Main Camera"]
    light = named["Directional Key Light"]
    configure_yard_view(scene, camera, light)
    camera["pose"]["position"] = [-.15, 8.6, 9.5]
    scene["entities"] = entities = [light, camera, named["FEM Physics World"], player, named["Target heading"]]

    rival = deepcopy(player)
    rival["name"] = "Computer Spider"
    # Sibling robots use identical part names for gait and unique serialization IDs.
    def identify(e, path):
        path = f"{path}/{e['name']}"
        e["uuid"] = new_id(path)
        for c in e["components"]:
            c["source_id"] = f"{e['uuid']}-{c['type']}"
        for child in e.get("children", ()):
            identify(child, path)
    identify(rival, "")
    component(rival, "SpiderCargoComponent")["computer_controlled"] = True
    for robot, x in ((player, -LANE), (rival, LANE)):
        component(robot, "SpiderCargoComponent")["delivery_enabled"] = False
        robot["children"][0]["pose"]["position"][0] = x
    shell = next(c for c in rival["children"][0]["children"] if c["name"] == "Cargo")
    component(shell, "MeshRenderer")["material"].update(uuid="spider-heading-material", name="Heading")
    entities.append(rival)

    floor = box(ground, "Starting straight", [0., -16., -.25], [17., 46., .5], "YardConcrete", collision=True)
    surfaces = [floor, ramp(ground, "Rise", -12., -15., 0., .20, 15., "YardSteel"),
                box(ground, "Crest", [0., -16., .10], [15., 2., .20], "YardSteel", collision=True),
                ramp(ground, "Descent", -17., -20., .20, 0., 15., "YardSteel")]
    entities.append(group("Walkable Terrain", surfaces))
    # Boundary rails follow the bends and leave the full road open for passing.
    points = [(0., 4.), (0., 0.), *GATES, (0., -38.)]
    for i, ((ax, ay), (bx, by)) in enumerate(zip(points, points[1:])):
        dx, dy = bx - ax, by - ay
        yaw = math.atan2(dx, -dy)
        for side in (-1, 1):
            rail = box(ground, f"Race rail {i} {side}", ((ax + bx)/2 + side*(HALF_WIDTH + .22),
                       (ay + by)/2, .40), (.32, math.hypot(dx, dy), .80), "YardSteel", collision=True)
            rail["pose"]["rotation"] = [0., 0., math.sin(yaw/2), math.cos(yaw/2)]
            entities.append(rail)
        for dash in range(math.ceil(abs(dy)/1.8)):
            f = (dash + .5)/math.ceil(abs(dy)/1.8)
            y = ay + dy*f
            z = .2 * max(0., min(1., (-12.-y)/3., (y+20.)/3.))
            line = box(ground, f"Centre stripe {i} {dash}", [ax+dx*f, y, z+.012],
                       [.11, .75, .014], "Arm")
            line["pose"]["rotation"] = [0., 0., math.sin(yaw/2), math.cos(yaw/2)]
            entities.append(line)

    for number, (cx, gy) in enumerate(GATES, 1):
        for side in (-1, 1):
            post_x = cx + side*(HALF_WIDTH + .22)
            entities.append(box(ground, f"Gate {number} post {side}", [post_x, gy, 1.65],
                                [.38, .45, 3.3], "Arm", collision=True, cast_shadow=True))
        if number == len(GATES):
            entities.append(box(ground, "Finish gantry", [cx, gy, 3.4],
                                [2*HALF_WIDTH + .8, .45, .35], "Arm", cast_shadow=True))
    for label, y in (("Grid", .1), ("Finish", GATES[-1][1])):
        for i in range(22):
            for row in (0, 1):
                entities.append(box(ground, f"{label} tile {i} {row}", [(i-10.5)*.51, y+row*.36, .012],
                                    [.51, .36, .014], "Leg" if (i+row)%2 else "Body"))

    board = group("Race board")
    board["pose"]["position"] = [-2.65, 5., 2.03]
    board["components"].append({"type": "WorldTextComponent", "source_id": "race-board-text",
                                "data": {"text": "W  /  START", "size": .15, "anchor": 0, "depth_test": False}})
    camera.setdefault("children", []).append(board)
    control = group("Race control")
    control["components"].append({"type": "SpiderRaceComponent", "source_id": "race-control",
                                  "data": {"enabled": True, "fixed_update_priority": -15.}})
    entities.append(control)
    return package


def check(pace):
    from termin.player.headless import HeadlessRuntime

    runtime = HeadlessRuntime(ROOT, SCENE)
    try:
        runtime.initialize()
        run_race(runtime, pace)
    finally:
        runtime.shutdown()


def run_race(runtime, pace):
    from termin.base import Action, Key
    from termin.physics_fem import FEMPhysicsWorldComponent

    lookup = runtime.scene.find_entity_by_name
    world = lookup("FEM Physics World").get_component(FEMPhysicsWorldComponent)
    race = lookup("Race control").get_python_component("SpiderRaceComponent")
    if not world.telemetry.initialized:
        raise RuntimeError("Race physics failed to initialize")
    player, bot = race.drivers
    if player._body.runtime_id == bot._body.runtime_id:
        raise RuntimeError("Drivers share a robot")
    for _ in range(1200):
        runtime.step(.001)
    press = SimpleNamespace(action=Action.PRESS.value, key=Key.W.value, handled=False)
    bot.on_key(press)
    if bot.speed or press.handled or race.started:
        raise RuntimeError("Computer consumed player input or started early")
    player.on_key(press)
    start = time.perf_counter()
    for step in range(90_000):
        if race.started and race.finish[0] is None:
            # Supply the test player's steering. The opponent always uses the game AI.
            cx, gy = GATES[race.gate[0]]
            pos = player._body.transform.global_position
            player.heading = math.atan2(cx - LANE - pos.x, max(1.5, pos.y - gy))
            player.speed = pace
        runtime.step(.001)
        if all(t is not None for t in race.finish):
            real = time.perf_counter() - start
            print(f"{race.result}; finish times {race.finish[0]:.2f}, {race.finish[1]:.2f} s; "
                  f"{(step+1)/1000:.2f} simulated s in {real:.2f} wall s ({(step+1)/1000/real:.2f}x)")
            return
        if not world.telemetry.initialized:
            raise RuntimeError("Physics stopped during the race")
    raise RuntimeError(f"Race did not finish: gates {race.gate}, times {race.finish}, "
                       f"drivers {[(d.status, str(d._body.transform.global_position)) for d in race.drivers]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--pace", type=float, default=.78)
    args = parser.parse_args()
    if args.check:
        check(args.pace)
    else:
        (ROOT / SCENE).write_text(json.dumps(race_scene(), indent=2) + "\n")
