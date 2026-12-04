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

from cargo_scene import (GANTRY_DECK, GANTRY_WIDTH, ROOT, box, cargo_crate, cargo_scene, component,
                         configure_yard_view, pendulum_gate, ramp, roller_lane)
from Scripts.SpiderCargo import GAIT_STALLED, SPRINT_PACE
from Scripts.SpiderRace import GATES, HALF_WIDTH, LANE, PENDULUMS, RELEASE_DISTANCE, ROLLERS, START_PACE

SCENE = "Scenes/SpiderRace.scene"


def new_id(name):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"termin-spider-race/{name}"))


def group(name, children=()):
    return {"name": name, "uuid": new_id(name), "components": [], "children": list(children),
            "pose": {"position": [0., 0., 0.], "rotation": [0., 0., 0., 1.]}}


def track_height(y):
    if -76. < y < -67.:
        return .14 * min(1., -67.-y, y+76.)
    if -117. < y < -81.:
        return GANTRY_DECK * min(1., (-81.-y)/5., (y+117.)/5.)
    # Three-metre ramps on either side of the twenty-centimetre crest.
    return .2 * max(0., min(1., (-12.-y)/3., (y+20.)/3.))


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
        component(robot, "SpiderCargoComponent").update(delivery_enabled=False, speed_limit=SPRINT_PACE)
        robot["children"][0]["pose"]["position"][0] = x
    shell = next(c for c in rival["children"][0]["children"] if c["name"] == "Cargo")
    component(shell, "MeshRenderer")["material"].update(uuid="spider-heading-material", name="Heading")
    entities.append(rival)

    floor = box(ground, "Starting straight", [0., -39.5, -.25], [20., 93., .5], "YardConcrete", collision=True)
    surfaces = [floor, ramp(ground, "Rise", -12., -15., 0., .20, 15., "YardSteel"),
                box(ground, "Crest", [0., -16., .10], [15., 2., .20], "YardSteel", collision=True),
                ramp(ground, "Descent", -17., -20., .20, 0., 15., "YardSteel")]
    surfaces.extend([
        ramp(ground, "Timber entry", -67., -68., 0., .14, 14., "YardWood"),
        box(ground, "Timber platform", [0., -71.5, .07], [14., 7., .14], "YardWood", collision=True),
        ramp(ground, "Timber exit", -75., -76., .14, 0., 14., "YardWood"),
        ramp(ground, "Bridge entry", -81., -86., 0., GANTRY_DECK, GANTRY_WIDTH, "YardSteel"),
        box(ground, "Bridge pit", [0., -99., -1.6], [17., 26., .5], "Ground", collision=True),
        box(ground, "Pendulum bridge", [0., -99., GANTRY_DECK-.15], [GANTRY_WIDTH, 26., .3],
            "YardSteel", collision=True, cast_shadow=True),
        ramp(ground, "Bridge exit", -112., -117., GANTRY_DECK, 0., GANTRY_WIDTH, "YardSteel"),
        box(ground, "Finish straight", [0., -131.5, -.25], [17., 39., .5], "YardConcrete", collision=True),
    ])
    entities.append(group("Walkable Terrain", surfaces))
    for y, side in ROLLERS.items():
        roller_lane(entities, ground, side, y, trigger_distance=RELEASE_DISTANCE, setback=2.)
    for side, y in PENDULUMS:
        pendulum_gate(entities, ground, side, y)
        for dx in (-.38, .38):
            entities.append(box(ground, f"Bridge guide {y} {dx}", [-side*1.7+dx, y, GANTRY_DECK+.012],
                                [.14, 2.6, .015], "Arm"))

    # Full-width straights reopen after each choke.
    points = [(0., 4.), (0., 0.), *((cx, y) for cx, y, _, _ in GATES), (0., GATES[-1][1]-6.)]
    for i, ((ax, ay), (bx, by)) in enumerate(zip(points, points[1:])):
        dx, dy = bx - ax, by - ay
        yaw = math.atan2(dx, -dy)
        for side in (-1, 1):
            if -117. < ay <= -86.:
                continue
            edge = 9.6 if -60. <= ay <= -36. else HALF_WIDTH + .22
            rail = box(ground, f"Race rail {i} {side}", (side*edge,
                       (ay + by)/2, .40), (.32, abs(dy), .80), "YardSteel", collision=True)
            entities.append(rail)
        for dash in range(math.ceil(abs(dy)/1.8)):
            f = (dash + .5)/math.ceil(abs(dy)/1.8)
            y = ay + dy*f
            z = track_height(y)
            line = box(ground, f"Centre stripe {i} {dash}", [ax+dx*f, y, z+.012],
                       [.11, .75, .014], "Arm")
            line["pose"]["rotation"] = [0., 0., math.sin(yaw/2), math.cos(yaw/2)]
            entities.append(line)

    for number, (cx, gy, opening, kind) in enumerate(GATES, 1):
        if kind not in ("chicane", "finish"):
            continue
        for side in (-1, 1):
            tip = cx + side * opening
            outer = side * (HALF_WIDTH + .22)
            if kind == "chicane":
                # Sloping wings close each side all the way to the road boundary.
                # A loose pair of crates forms the nose. Legs can shove them into the race.
                crate_ground = track_height(gy)
                for level in range(2):
                    entities.append(cargo_crate(ground, f"Chicane {number} crate {side} {level}",
                                                [tip - .58*side, gy, crate_ground + .31 + .62*level]))
                dx, dy = tip - outer, -3.2
                angle = math.atan2(dx, -dy)
                wing = box(ground, f"Chicane {number} wing {side}", [(outer+tip)/2, gy-dy/2, .63],
                           [.44, math.hypot(dx, dy), 1.26], "YardSteel", collision=True, cast_shadow=True)
                wing["pose"]["rotation"] = [0., 0., math.sin(angle/2), math.cos(angle/2)]
                entities.append(wing)
                for stripe in range(3):
                    f = (stripe + .5)/3
                    cap = box(ground, f"Chicane {number} stripe {side} {stripe}",
                              [outer+dx*f, gy-dy*(1-f), 1.27], [.45, .35, .02], "Arm")
                    cap["pose"]["rotation"] = wing["pose"]["rotation"]
                    entities.append(cap)
            post_x = tip + side * .19
            height = 3.4 if kind == "finish" else 2.1
            entities.append(box(ground, f"Gate {number} post {side}", [post_x, gy, height/2],
                                [.38, .45, height], "Arm", collision=True, cast_shadow=True))
        if kind == "finish":
            entities.append(box(ground, "Finish gantry", [cx, gy, 3.4],
                                [2*opening + .8, .45, .35], "Arm", cast_shadow=True))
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


def check(pace, clear, stopped_rollers=False):
    from termin.player.headless import HeadlessRuntime

    runtime = HeadlessRuntime(ROOT, SCENE)
    try:
        runtime.initialize()
        if stopped_rollers:
            check_stopped_rollers(runtime)
        else:
            run_race(runtime, pace, clear)
    finally:
        runtime.shutdown()


def robot_colliders(body):
    from termin.colliders.collider_component import ColliderComponent

    parts = {}
    pending = [body]
    while pending:
        entity = pending.pop()
        collider = entity.get_component(ColliderComponent)
        if collider is not None:
            parts[collider.attached_collider] = entity.name
        pending.extend(entity.children())
    return parts


def start_race(runtime):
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
    return race, world


def check_stopped_rollers(runtime):
    from termin.base import Action, Key
    from termin.geombase import Screw3, Vec3
    from termin.physics_fem import FEMRigidBodyComponent

    race, _ = start_race(runtime)
    player, bot = race.drivers
    # Interrupt one launch on the racing line and one on the tray.
    stop_at = {-48.: 1.1, -60.: 7.98}
    for step in range(100_000):
        runtime.step(.001)
        if race.started and player.speed:
            player.on_key(SimpleNamespace(action=Action.PRESS.value, key=Key.SPACE.value, handled=False))
        for y in tuple(stop_at):
            ball = race.rollers[y]
            if ROLLERS[y] * ball.transform.global_position.x < stop_at[y]:
                body = ball.get_component(FEMRigidBodyComponent)
                if not body.set_velocity_local(Screw3(Vec3(0., 0., 0.), Vec3(0., 0., 0.))):
                    raise RuntimeError(f"Could not stop roller at {y}")
                del stop_at[y]
        if (not stop_at and bot._body.transform.global_position.y < min(ROLLERS) - 4.
                and GATES[race.gate[1]][1] < min(ROLLERS)):
            print(f"CPU passed both stopped rollers in {(step + 1)/1000:.2f} s")
            return
    raise RuntimeError(f"Stopped-roller run stalled at gate {race.gate[1]}, pending stops {stop_at}")


def run_race(runtime, pace, clear):
    from termin.base import Action, Key
    from termin.collision import CollisionWorld

    race, world = start_race(runtime)
    player, bot = race.drivers
    lookup = runtime.scene.find_entity_by_name
    collisions = CollisionWorld.from_scene(runtime.scene)
    first, second = [robot_colliders(d._body) for d in race.drivers]
    contacts = set()
    choke_contacts = set()
    last_y = bot._body.transform.global_position.y
    peak_speed = 0.
    crossed_rollers = set()
    bobs = {y: lookup(f"Pendulum {abs(int(y))}") for _, y in PENDULUMS}
    swing = {y: [] for y in bobs}
    start = time.perf_counter()
    for step in range(320_000):
        if clear and race.started and player.speed:
            player.on_key(SimpleNamespace(action=Action.PRESS.value, key=Key.SPACE.value, handled=False))
        elif not clear and race.started and race.finish[0] is None:
            # Supply the test player's steering. The opponent always uses the game AI.
            pos = player._body.transform.global_position
            x, gy, speed = race.driving_target(0, pos, pace)
            player.heading = math.atan2(x - pos.x, max(1.5, pos.y - gy))
            if player.status in (*GAIT_STALLED, "Down"):
                player.on_key(SimpleNamespace(action=Action.PRESS.value, key=Key.R.value, handled=False))
            elif player.status != "Getting up":
                player.speed = speed
        runtime.step(.001)
        if (step+1) % 1000 == 0:
            y = bot._body.transform.global_position.y
            peak_speed = max(peak_speed, last_y - y)
            last_y = y
        if step % 100 == 0:
            for y, side in ROLLERS.items():
                if side * race.rollers[y].transform.global_position.x < -2.8:
                    crossed_rollers.add(y)
            for y, bob in bobs.items():
                if any(abs(d._body.transform.global_position.y - y) < 3. for d in race.drivers):
                    swing[y].append(bob.transform.global_position.x)
        if race.finish[1] is not None and (clear or race.finish[0] is not None):
            spans = [max(xs)-min(xs) if xs else 0. for xs in swing.values()]
            if len(crossed_rollers) != len(ROLLERS) or min(spans) < 2.:
                raise RuntimeError(f"Inactive hazards: rollers {crossed_rollers}, pendulum spans {spans}")
            print(f"Both rollers crossed; pendulum spans near racers: {spans[0]:.2f}, {spans[1]:.2f} m")
            if clear:
                if race.finish[1] > 170. or peak_speed < 1.3:
                    raise RuntimeError(f"Slow clear run: {race.finish[1]:.2f} s, peak {peak_speed:.2f} m/s")
                print(f"Clear run: CPU {race.finish[1]:.2f} s, peak over 1 s {peak_speed:.2f} m/s")
                return
        if not clear and step % 40 == 0:
            for patch in collisions.detect_contacts():
                a, b = patch.collider_a, patch.collider_b
                if b in first:
                    a, b = b, a
                if a in first and b in second:
                    contacts.add((first[a], second[b]))
                    y = patch.points[0].point_on_a_world.y
                    for gate, (_, gate_y, _, kind) in enumerate(GATES, 1):
                        if kind == "chicane" and abs(y - gate_y) < 3.5:
                            choke_contacts.add(gate)
        if all(t is not None for t in race.finish):
            if pace == START_PACE and len(choke_contacts) < 2:
                raise RuntimeError(f"Expected robot contacts in multiple chicanes, saw {choke_contacts}")
            print(f"Robot contacts: {len(contacts)} distinct part pairs, chicanes {sorted(choke_contacts)}")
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
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check", action="store_true")
    checks.add_argument("--check-clear", action="store_true", help="Time the computer with the player stopped")
    checks.add_argument("--check-stopped-rollers", action="store_true", help="Interrupt both launches and verify CPU progress")
    parser.add_argument("--pace", type=float, default=START_PACE)
    args = parser.parse_args()
    if args.check or args.check_clear or args.check_stopped_rollers:
        check(args.pace, args.check_clear, args.check_stopped_rollers)
    else:
        (ROOT / SCENE).write_text(json.dumps(race_scene(), indent=2) + "\n")
