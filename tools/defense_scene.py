"""Generate the gate-defense arena from the two articulated race robots."""
import argparse
import json
from pathlib import Path
import sys
from uuid import NAMESPACE_URL, uuid5

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cargo_scene import ROOT, box, component, course_ball
from race_scene import group
from Scripts.SpiderDefense import ARM_REST, DECK_HALF_WIDTH, GATE_Y, RACK_Y, RAIDERS, TOWER_X


SCENE = "Scenes/GateDefense.scene"


def defense_scene():
    from termin.geombase import Pose3, Quat, Vec3

    package = json.loads((ROOT / "Scenes/SpiderRace.scene").read_text())
    scene = package["scene"]
    named = {e["name"]: e for e in scene["entities"]}
    ground = named["Walkable Terrain"]["children"][0]
    camera = named["Main Camera"]
    scene["uuid"] = str(uuid5(NAMESPACE_URL, "termin-spider-control/gate-defense"))
    scene["entities"] = entities = [camera, named["Directional Key Light"], named["FEM Physics World"]]
    for i, original in enumerate(("Spider Generator", "Computer Spider")):
        robot = named[original]
        robot["name"] = RAIDERS[i]
        robot["children"][0]["pose"]["position"][:2] = [(-.3, .9)[i], (5.4, 10.)[i]]
        component(robot, "SpiderCargoComponent").update(computer_controlled=True, speed_limit=(1.15, 1.55)[i])
        entities.append(robot)

    def block(name, pos, size, material, solid=False):
        return box(ground, name, pos, size, material, collision=solid, cast_shadow=size[2] > .1)

    bridge = block("Gate bridge", (0., 1.5, -.25), (2*DECK_HALF_WIDTH, 22., .5), "YardConcrete", True)
    entities.append(group("Walkable Terrain", [bridge]))
    yard = [block("Dry basin", (0., 1., -2.35), (40., 46., .7), "Ground", True),
            block("Tower platform", (TOWER_X-.55, 0., -.5), (4.6, 8.6, 3.), "YardSteel", True)]
    for side in (-1, 1):
        for i, y in enumerate(range(-9, 13, 2)):
            yard.append(block(f"Bridge edge {side} {i}", (side*(DECK_HALF_WIDTH-.16), y, .012),
                              (.14, 1.45, .02), "Arm"))
        for y in (-7, 0, 7):
            yard.append(block(f"Bridge pier {side} {y}", (side*(DECK_HALF_WIDTH-.6), y, -1.2),
                              (.68, .9, 1.8), "YardSteel"))
        yard.append(block(f"Gate upright {side}", (side*(DECK_HALF_WIDTH-.1), GATE_Y, 1.55),
                          (.35, .48, 3.1), "YardSteel", True))
        yard.append(block(f"Gate lamp {side}", (side*(DECK_HALF_WIDTH-.1), GATE_Y-.26, 2.45),
                          (.23, .06, .85), "Heading"))
    yard.append(block("Gate lintel", (0., GATE_Y, 3.25), (2*DECK_HALF_WIDTH+.2, .5, .36), "YardSteel"))
    for i in range(20):
        yard.append(block(f"Gate threshold {i}", ((i-9.5)*DECK_HALF_WIDTH/10, GATE_Y, .018),
                          (DECK_HALF_WIDTH/10, .4, .024), "Heading" if i % 2 else "Body"))
    for y in range(-5, 12, 2):
        yard.append(block(f"Road dash {y}", (0., y, .012), (.12, .68, .018), "Leg"))
    entities.append(group("Arena", yard))

    for i, y in enumerate(RACK_Y):
        entities.append(course_ball(ground, f"Pulse {i+1}", (TOWER_X, y, 1.44), .44, 13., "Amber"))
    arm = group("Throwing arm", [
        block("Swing beam", (.60, 0., 0.), (2.9, .36, .24), "YardWood"),
        block("Cradle", (1.75, 0., .02), (.82, .93, .12), "Arm"),
        block("Counterweight", (-.66, 0., 0.), (.92, 1.04, .81), "Body")])
    arm["pose"]["position"] = [-1.65, 0., 1.72]
    tilt = Pose3.rotateY(ARM_REST).ang
    arm["pose"]["rotation"] = [tilt.x, tilt.y, tilt.z, tilt.w]
    carriage = group("Catapult carriage", [arm])
    carriage["pose"]["position"] = [TOWER_X, RACK_Y[0], 0.]
    for side in (-1, 1):
        carriage["children"].append(block(f"Carriage skid {side}", (-1.05, side*.57, 1.12),
                                          (2.45, .23, .24), "YardWood"))
        carriage["children"].append(block(f"Pivot cheek {side}", (-1.65, side*.47, 1.49),
                                          (.60, .24, 1.03), "YardSteel"))
    entities.extend([carriage, block("Aim marker", (0., 0., .045), (1.55, .19, .05), "Heading")])

    eye = Vec3(-19., -13., 15.)
    q = Quat.look_rotation(Vec3(-4.4, .9, .35) - eye)
    camera["pose"] = {"position": [eye.x, eye.y, eye.z], "rotation": [q.x, q.y, q.z, q.w]}
    package["editor"]["camera"].update(camera["pose"], radius=21.)
    package["editor"]["expanded_entities"] = []
    camera["children"] = []
    for name, title, size, z in (("Defense readout", "GATE DEFENSE   /   SPACE TO START", .14, 1.64),
                                 ("Defense keys", "A / D   AIM      SPACE   LAUNCH", .103, 1.41)):
        label = group(name)
        label["pose"]["position"] = [-3.02, 5., z]
        label["components"].append({"type": "WorldTextComponent", "source_id": label["uuid"] + "-text",
                                    "data": {"text": title, "size": size, "anchor": 0, "depth_test": False}})
        camera["children"].append(label)
    control = group("Gate defense")
    control["components"].append({"type": "SpiderDefenseComponent", "source_id": "gate-defense-control",
                                  "data": {"enabled": True, "fixed_update_priority": -15.}})
    entities.append(control)
    return package


def play_check(runtime, scenario):
    from types import SimpleNamespace
    from termin.base import Action, Key
    game = runtime.scene.find_entity_by_name("Gate defense").get_python_component("SpiderDefenseComponent")

    def key(code, action=Action.PRESS):
        event = SimpleNamespace(action=action.value, key=code.value, handled=False)
        game.on_key(event)
        assert event.handled

    for _ in range(72):
        runtime.step(1/60)
    assert game.phase == "Ready" and all(d._anchored for d in game.drivers)
    # The single-throw replay uses exactly the same opening as the full defense.
    throws = {"held": (84, 228, 384, 1650, 1800, 1950), "breached": (),
              "clear-shot": (30,), "recovery": (84,)}[scenario]
    turns = {}
    if scenario in ("held", "recovery"):
        turns = {0: (Key.A, Action.PRESS), 30: (Key.A, Action.RELEASE)}
    if scenario == "held":
        for start, end in ((210, 219), (368, 377), (515, 543)):
            turns[start] = Key.D, Action.PRESS
            turns[end] = Key.D, Action.RELEASE

    raider = game.drivers[0]
    recovery_y = None
    walked_after_recovery = False
    farthest_ball_x = TOWER_X
    key(Key.SPACE)
    for frame in range(60 * 41):
        if frame in turns:
            key(*turns[frame])
        if frame in throws:
            key(Key.SPACE)
            key(Key.SPACE)  # Ignore a second press during reload.
        runtime.step(1/60)
        if scenario == "clear-shot":
            farthest_ball_x = max(farthest_ball_x, game.balls[0].transform.global_position.x)
        if scenario == "recovery" and frame >= throws[0]:
            y = raider._body.transform.global_position.y
            if raider.status == "Getting up" and recovery_y is None:
                recovery_y = y
            if recovery_y is not None and raider.status == "Walking" and y < recovery_y - 2.:
                walked_after_recovery = True
        if game.phase != "Defending":
            break
    assert game.shots == len(throws), game.shots
    if scenario == "held":
        assert game.phase == "Held" and game.results == ["off bridge", "off bridge"], game.results
        assert all(d._body.transform.global_position.z < 0. for d in game.drivers)
    elif scenario == "breached":
        assert game.phase == "Breached" and game.results == ["escaped", "escaped"], game.results
    elif scenario == "clear-shot":
        assert farthest_ball_x >= 0., farthest_ball_x
    else:
        assert walked_after_recovery and game.results[0] == "escaped", (recovery_y, game.results)
    print(f"{game.phase} after {game.elapsed:.2f} s, {game.shots} throws, raiders {game.results}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", choices=("held", "breached", "clear-shot", "recovery"), help="Play a round in the headless runtime")
    args = parser.parse_args()
    if args.check:
        from termin.player.headless import HeadlessRuntime

        runtime = HeadlessRuntime(ROOT, SCENE)
        try:
            runtime.initialize()
            play_check(runtime, args.check)
        finally:
            runtime.shutdown()
    else:
        (ROOT / SCENE).write_text(json.dumps(defense_scene(), indent=2) + "\n")
