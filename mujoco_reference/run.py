"""Matched landing, settling and loaded hip sweep; run with the selected engine's Python."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # embedded Termin Python omits script dir
from export_model import MODEL, SOURCE, walk

HIP = "Middle Left Hip Pitch"
DURATION = 4
FEET = [f"{row} {side} Foot Contact" for row in ("Front", "Middle", "Rear") for side in ("Left", "Right")]


def command(t):
    # Smooth 0 -> 5 -> 0 degree excursion between 1 and 3 seconds.
    return math.radians(2.5) * (1 - math.cos(math.pi * (t - 1))) if 1 < t < 3 else 0.


def record(args, joints, advance, observe):
    dt = args.dt
    frames = []
    times = np.arange(round(DURATION / dt) + 1) * dt
    offsets = np.array([command(t) for t in times]) if args.motion == "sweep" else np.zeros_like(times)
    for i, t in enumerate(times):
        frames.append(observe())
        if i < len(times) - 1:
            advance(offsets[i])
    body, feet, q, torque = (np.stack(values) for values in zip(*frames))
    if not all(np.isfinite(a).all() for a in (body, feet, q, torque)):
        raise ValueError("Nonfinite trajectory")
    np.savez_compressed(args.output, torque=torque, t=times, body=body, feet=feet, q=q, joints=joints, foot_names=FEET,
                        hip_offset_rad=offsets)


def run_mujoco(args):
    import mujoco as mj
    m = mj.MjModel.from_xml_path(str(args.model))
    m.opt.timestep = args.dt
    m.opt.noslip_iterations = args.noslip_iterations
    d = mj.MjData(m)
    joints = [m.actuator(i).name for i in range(m.nu)]
    addresses = [m.joint(j).qposadr[0] for j in joints]
    sites = [m.site(j).id for j in FEET]
    base = m.body("Spider Body").id
    hip = m.actuator(HIP).id

    def advance(angle):
        d.ctrl[hip] = angle
        mj.mj_step(m, d)
        mj.mj_kinematics(m, d)  # positions at end of step

    def observe():
        return d.xpos[base].copy(), d.site_xpos[sites], d.qpos[addresses], d.actuator_force.copy()

    mj.mj_forward(m, d)
    record(args, joints, advance, observe)
    if np.any(d.warning.number):
        raise RuntimeError(f"MuJoCo warnings: {d.warning.number}")


def run_termin(args):
    from termin.bootstrap import bootstrap_player, shutdown_runtime
    from termin.engine._engine_native.scene import SceneMode
    from termin.scene import TcScene
    from termin.physics_fem import FEMArticulationComponent, FEMArticulationMotorComponent

    source = json.loads(args.scene.read_text())["scene"]
    joints = []
    for e in walk(source["entities"]):
        e["components"] = [c for c in e["components"] if c["type"].startswith("FEM") or
                           c["type"] in ("ColliderComponent", "RotatorComponent")]
        if any(c["type"] == "RotatorComponent" for c in e["components"]):
            joints.append(e["name"])
    bootstrap_player()
    scene = TcScene.create("Spider comparison")
    try:
        scene.load_from_data(source)
        scene.fixed_timestep = args.dt
        scene.time_scale = 1.
        scene.set_mode(SceneMode.PLAY)
        scene.update(0.)  # initialize the physics world before the first sample
        entity = scene.find_entity_by_name
        base = entity("Spider Body")
        articulation = base.get_component(FEMArticulationComponent)
        feet = [entity(name) for name in FEET]
        rotators = [entity(name).get_tc_component("RotatorComponent") for name in joints]
        servo = entity(HIP).get_tc_component("FEMJointServoComponent")
        motors = [entity(name).get_component(FEMArticulationMotorComponent) for name in joints]
        target = servo.require_field("target_coordinate")

        def advance(angle):
            servo.set_field("target_coordinate", target + math.degrees(angle))
            scene.update(args.dt)
            if not articulation.initialized:
                raise RuntimeError("Termin articulation lost initialization")

        def position(e):
            v = e.transform.global_position
            return [v.x, v.y, v.z]

        def observe():
            angles = [r.require_field("coordinate")[0] for r in rotators]
            return position(base), [position(e) for e in feet], np.radians(angles), [m.applied_effort for m in motors]

        record(args, joints, advance, observe)
    finally:
        scene.destroy()
        shutdown_runtime()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=("mujoco", "termin"))
    p.add_argument("output", type=Path)
    p.add_argument("--dt", type=float, default=.002, choices=(.0005, .001, .002, .005))
    p.add_argument("--motion", choices=("sweep", "hold"), default="sweep")
    p.add_argument("--noslip-iterations", type=int, default=0, help="MuJoCo friction post-processing iterations")
    p.add_argument("--scene", type=Path, default=SOURCE)
    p.add_argument("--model", type=Path, default=MODEL)
    args = p.parse_args()
    if args.noslip_iterations < 0 or (args.engine == "termin" and args.noslip_iterations):
        p.error("--noslip-iterations requires MuJoCo and a nonnegative integer")
    (run_mujoco if args.engine == "mujoco" else run_termin)(args)
