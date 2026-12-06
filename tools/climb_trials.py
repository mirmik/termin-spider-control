"""Measure physical climbs on the CargoYard spider with a controlled approach."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cargo_scene import ROOT, cargo_crate, component, position, ramp
from Scripts.SpiderCargo import GAIT_STALLED, SPEED_INCREMENT
from termin.base import Action, Key
from termin.colliders.collider_component import ColliderComponent
from termin.collision import CollisionWorld
from termin.player.headless import HeadlessRuntime


SIZE = (7.6, 4.8)
HEIGHTS = (.50, .60)
ANGLES = (-45, -30, -15, 0, 15, 30, 45)
GAPS = (2.05, 2.45)
PREFIX = "CLIMB_RESULT "


def fixture(height, angle, gap, terrain_profile):
    package = json.loads((ROOT / "Scenes/CargoYard.scene").read_text())
    scene = package["scene"]
    named = {e["name"]: e for e in scene["entities"]}
    terrain = named["Walkable Terrain"]
    apron = next(e for e in terrain["children"] if e["name"] == "Receiving apron")
    terrain["children"] = [apron]
    apron["pose"]["position"] = [0., 0., -.25]
    for kind, field in (("MeshComponent", "mesh_offset_scale"), ("ColliderComponent", "box_size")):
        component(apron, kind)[field] = [40., 40., .5]
    if terrain_profile == "ridges":
        # Separate strips leave some feet on level ground during an oblique approach.
        for side in (-1, 1):
            offset = .30 if side > 0 else 0.
            profile = ((3.5, 0.), (2.65, .10), (1.80, 0.), (1.10, .07), (.35, 0.))
            for j, ((y0, z0), (y1, z1)) in enumerate(zip(profile, profile[1:])):
                strip = ramp(apron, f"Ridge {side} {j}", y0 + offset, y1 + offset, z0, z1,
                             9., "YardConcrete")
                strip["pose"]["position"][0] = side * 4.5
                terrain["children"].append(strip)
    crate = cargo_crate(apron, "Trial obstacle", [0., -SIZE[1]/2, height/2], size=(*SIZE, height), mass=3.)
    scene["entities"] = [e for e in scene["entities"] if e["name"] in
                         {"FEM Physics World", "Spider Generator", "Walkable Terrain", "Main Camera",
                          "Directional Key Light", "Target heading", "Delivery pad"}] + [crate]
    generator = named["Spider Generator"]
    component(generator, "SpiderCargoComponent")["delivery_enabled"] = False
    pose = generator["children"][0]["pose"]
    if terrain_profile == "ridges":
        # Settle from above the highest approach tile. The level spawn has only
        # 5 cm under its toes and would intersect the 10 cm ramp at time zero.
        pose["position"][2] += .10
    yaw = math.radians(angle)
    pose["position"][:2] = [-(SIZE[1]/2 + gap) * math.tan(yaw), gap]
    pose["rotation"] = [0., 0., math.sin(yaw/2), math.cos(yaw/2)]
    return package


def key(controller, code, action=Action.PRESS):
    event = SimpleNamespace(key=code.value, action=action.value, handled=False)
    controller.on_key(event)
    if not event.handled:
        raise RuntimeError(f"Unconsumed control input {code}")


def upper_contacts(collision, lid, indices, up):
    contacts = set()
    for patch in collision.detect_contacts():
        a, b = patch.collider_a, patch.collider_b
        if a == lid and b in indices and np.dot(tuple(patch.normal_world), up) > .85:
            contacts.add(indices[b])
        if b == lid and a in indices and np.dot(tuple(patch.normal_world), up) < -.85:
            contacts.add(indices[a])
    return contacts


def planned_point(controller, index, step):
    support = controller._swing_supports.get(index)
    if support is None:
        return step.landing
    pose = support.world_transform()
    return np.asarray(tuple(pose.transform_point(controller._landing_local[index])))


def measure(runtime, height, angle, gap, terrain_profile, trace=None, pace=.30):
    scene = runtime.scene
    owner = scene.find_entity_by_name("Spider Generator")
    ctl = owner.get_python_component("SpiderCargoComponent")
    crate = scene.find_entity_by_name("Trial obstacle")
    lid = crate.get_component(ColliderComponent).attached_collider
    collision = CollisionWorld.from_scene(scene)
    indices = {f.get_component(ColliderComponent).attached_collider: i for i, f in enumerate(ctl._feet)}
    for _ in range(1200):
        runtime.step(.001)
    if ctl.status != "Parked":
        raise RuntimeError(f"Invalid initial stance: {ctl.status}")
    start_z = position(ctl._body)[2]
    key(ctl, Key.C)
    for _ in range(math.ceil(round(pace / SPEED_INCREMENT, 6))):
        key(ctl, Key.W)
    if not math.isclose(ctl.speed, pace):
        raise RuntimeError(f"Requested {pace:g} m/s, controller accepted {ctl.speed:g} m/s")

    seen, top_stride = set(), set()
    plants, aims = {}, {}
    released = False
    entered = None
    status = "timeout"
    fwd = np.array([math.sin(math.radians(angle)), -math.cos(math.radians(angle)), 0.])
    travel = 0.
    for tick in range(2500):
        for _ in range(20):
            runtime.step(.001)
        pose = np.asarray(crate.model_matrix()).reshape(4, 4)
        body = np.asarray(ctl._body.model_matrix()).reshape(4, 4)
        feet = np.stack([position(f) for f in ctl._feet])
        local_feet = (feet - body[:3, 3]) @ body[:3, :3]
        on_lid = upper_contacts(collision, lid, indices, pose[:3, 2])
        seen.update(on_lid)
        for i in (0, 1):
            if i not in aims and ctl._swing_supports.get(i) == lid:
                pt = planned_point(ctl, i, ctl._ledge_steps[i])
                aims[i] = ((pt - body[:3, 3]) @ body[:3, :3])[:2]
            if i not in plants and i in on_lid and ctl._foot_supports[i] == lid:
                plants[i] = local_feet[i, :2]
        if not released and {0, 1} <= on_lid:
            key(ctl, Key.C, Action.RELEASE)
            released = True
        material = (feet - pose[:3, 3]) @ pose[:3, :3]
        trunk = (body[:3, 3] - pose[:3, 3]) @ pose[:3, :3]
        inside = np.all(abs(material[:, :2]) <= np.asarray(SIZE)/2 + ctl._tip_radius)
        above = np.all(material[:, 2] >= height/2 - .02)
        upright = body[2, 2] > .90 and body[2, 3] - start_z >= height - .16
        if released and inside and above and upright:
            if entered is None:
                entered = trunk
                course = fwd @ pose[:3, :3]
            top_stride.update(on_lid)
            travel = float((trunk - entered) @ course)
            if travel >= .30 and len(top_stride) == 6 and len(plants) == 2:
                # Both the command and the loaded tip must land forward and inboard
                # of the ordinary stance, measured in the spider frame at each event.
                forward_reach = all(abs(x) <= abs(ctl._home_feet[i, 0]) - .10
                                    and y <= ctl._home_feet[i, 1] - .15
                                    for samples in (aims, plants) for i, (x, y) in samples.items())
                status = "pass" if len(aims) == 2 and forward_reach else "front placement"
        else:
            entered = None
            top_stride.clear()
            travel = 0.
        if trace is not None:
            steps = getattr(ctl, "_ledge_steps", {}) if ctl._swing_time is not None else {}
            trace.write(json.dumps(dict(t=round(.02*(tick+1), 3), body=body.tolist(),
                                        feet=feet.tolist(), crate=pose.tolist(), contacts=sorted(on_lid),
                                        goals={int(i): planned_point(ctl, i, s).tolist() for i, s in steps.items()},
                                        released=released, group=int(ctl._step_group)))+"\n")
        if ctl.status in (*GAIT_STALLED, "Down", "Physics unavailable"):
            status = ctl.status
        if status != "timeout":
            break
    return dict(height=height, angle=angle, gap=gap, terrain=terrain_profile, pace=pace, result=status,
                ascended=status in ("pass", "front placement"), t=round((tick+1)*.02, 2),
                contacts=sorted(seen), aims={i: p.round(3).tolist() for i, p in aims.items()},
                plants={i: p.round(3).tolist() for i, p in plants.items()},
                home=ctl._home_feet[:2].round(3).tolist(), released=released,
                rise=round(body[2, 3]-start_z, 3), travel=round(travel, 3))


def run_case(height, angle, gap, terrain_profile, trace=None, pace=.30):
    package = fixture(height, angle, gap, terrain_profile)
    cache = ROOT / ".termin"
    cache.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="climb-trial-", dir=cache) as folder:
        path = Path(folder) / "ClimbTrial.scene"
        path.write_text(json.dumps(package))
        runtime = HeadlessRuntime(ROOT, path.relative_to(ROOT).as_posix())
        try:
            runtime.initialize()
            return measure(runtime, height, angle, gap, terrain_profile, trace, pace)
        finally:
            runtime.shutdown()


def subprocess_case(case, pace=.30):
    height, angle, gap, terrain = case
    proc = subprocess.run([sys.executable, __file__, "--case", str(height), str(angle), str(gap),
                           "--terrain", terrain, "--pace", str(pace)], capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith(PREFIX):
            result = json.loads(line[len(PREFIX):])
            if proc.returncode == (0 if result["result"] == "pass" else 1):
                return result
    raise RuntimeError(f"Trial {case} failed to run:\n{proc.stdout[-1000:]}\n{proc.stderr[-1500:]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=float, nargs=3, metavar=("HEIGHT", "ANGLE", "GAP"))
    parser.add_argument("--height", type=float, help="Test one ledge height over all approaches")
    parser.add_argument("--pace", type=float, choices=(.15, .30, .45, .60, .75, .90, 1.05, 1.15),
                        default=.30, help="Walking speed commanded with W, in m/s")
    parser.add_argument("--terrain", choices=("level", "ridges"), help="Select an approach surface")
    parser.add_argument("--trace", type=Path, help="Record a single trial as JSON lines")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--output", type=Path, help="Save the trial results as JSON")
    parser.add_argument("--samples", type=int, help="Run a seeded sample of approaches")
    parser.add_argument("--seed", type=int, default=4018, help="Seed for --samples")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.samples is not None and (args.samples < 1 or args.case):
        parser.error("--samples needs a positive count and runs separately from --case")
    if args.height is not None and (args.case or not math.isfinite(args.height) or args.height <= 0.):
        parser.error("--height needs a positive height and runs separately from --case")
    if args.case:
        height, angle, gap = args.case
        if not all(map(math.isfinite, args.case)) or height <= 0. or gap <= 0. or abs(angle) >= 90.:
            parser.error("Use positive height and gap and an approach angle between −90° and +90°")
        if args.trace:
            with args.trace.open("w") as trace:
                result = run_case(*args.case, args.terrain or "level", trace, args.pace)
        else:
            result = run_case(*args.case, args.terrain or "level", pace=args.pace)
        print(PREFIX + json.dumps(result))
        results = [result]
    else:
        if args.trace:
            parser.error("--trace requires --case")
        heights = HEIGHTS if args.height is None else (args.height,)
        cases = [(h, a, g, "level") for h in heights for a in ANGLES for g in GAPS]
        cases += [(h if args.height is None else args.height, a, g, "ridges") for a in (-37, -8, 23, 38)
                  for h, g in ((.55, 2.25), (.58, 2.70))]
        if args.samples:
            rng = random.Random(args.seed)
            cases = [(round(rng.uniform(.50, .60), 3) if args.height is None else args.height,
                      round(rng.uniform(-45., 45.), 1),
                      round(rng.uniform(2.05, 2.70), 3), args.terrain or ("level", "ridges")[i % 2])
                     for i in range(args.samples)]
        elif args.terrain:
            cases = [case for case in cases if case[-1] == args.terrain]
        # Project Python and the native modules initialize once before independent
        # processes exercise their own physics worlds.
        results = [subprocess_case(cases[0], args.pace)]
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            results.extend(pool.map(lambda case: subprocess_case(case, args.pace), cases[1:]))
        for r in results:
            print(f"{r['terrain']:6} {r['height']:.3f} m {r['angle']:+5.1f}° gap {r['gap']:.3f} m   "
                  f"{r['result']:18} t={r['t']:5.2f}s  feet={len(r['contacts'])}/6")
    if args.output:
        args.output.write_text(json.dumps(results, indent=2)+"\n")
    passed = sum(r["result"] == "pass" for r in results)
    ascended = sum(r["ascended"] for r in results)
    print(f"{ascended}/{len(results)} climbed and walked on top. "
          f"{passed}/{len(results)} passed all checks including front placement.")
    return passed == len(results)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
