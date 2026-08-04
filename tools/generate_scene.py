#!/usr/bin/env python3
"""Generate the baseline Termin scene for the spider robot.

The source of truth is deliberately compact and reviewable here.  The generated
scene remains checked in so the Termin editor can open the project directly.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = ROOT / "Scenes" / "Main.scene"
DEG_TO_RAD = "0.017453292519943295"

CUBE = {
    "uuid": "00000000-0000-0000-0003-000000000001",
    "name": "Cube",
    "type": "uuid",
    "kind": "tc_mesh",
}
SPHERE = {
    "uuid": "00000000-0000-0000-0003-000000000002",
    "name": "Sphere",
    "type": "uuid",
    "kind": "tc_mesh",
}

MATERIALS = {
    "body": ("spider-body-material", "Body"),
    "joint": ("spider-joint-material", "Joint"),
    "leg": ("spider-leg-material", "Leg"),
    "arm": ("spider-arm-material", "Arm"),
    "ground": ("spider-ground-material", "Ground"),
}


def quaternion(axis: tuple[float, float, float], degrees: float) -> list[float]:
    half = math.radians(degrees) * 0.5
    scale = math.sin(half)
    return [axis[0] * scale, axis[1] * scale, axis[2] * scale, math.cos(half)]


def quaternion_multiply(left: list[float], right: list[float]) -> list[float]:
    lx, ly, lz, lw = left
    rx, ry, rz, rw = right
    return [
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
        lw * rw - lx * rx - ly * ry - lz * rz,
    ]


def component(source_id: str, type_name: str, data: dict[str, Any]) -> dict[str, Any]:
    return {"source_id": source_id, "type": type_name, "data": data}


def entity(
    key: str,
    name: str,
    position: list[float] | None = None,
    rotation: list[float] | None = None,
    components: list[dict[str, Any]] | None = None,
    children: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "uuid": f"spider-{key}",
        "name": name,
        "priority": 0.0,
        "visible": True,
        "enabled": True,
        "pickable": True,
        "selectable": True,
        "layer": 0.0,
        "flags": 0.0,
        "pose": {
            "position": position or [0.0, 0.0, 0.0],
            "rotation": rotation or [0.0, 0.0, 0.0, 1.0],
        },
        "scale": [1.0, 1.0, 1.0],
        "components": components or [],
    }
    if children:
        result["children"] = children
    return result


def visual(
    key: str,
    mesh: dict[str, Any],
    scale: list[float],
    material_name: str,
    *,
    cast_shadow: bool = True,
    offset: list[float] | None = None,
) -> list[dict[str, Any]]:
    material_uuid, display_name = MATERIALS[material_name]
    return [
        component(
            f"spider-{key}-mesh",
            "MeshComponent",
            {
                "enabled": True,
                "mesh_generated": False,
                "mesh": mesh,
                "mesh_offset_enabled": True,
                "mesh_offset_position": offset or [0.0, 0.0, 0.0],
                "mesh_offset_euler": [0.0, 0.0, 0.0],
                "mesh_offset_scale": scale,
            },
        ),
        component(
            f"spider-{key}-renderer",
            "MeshRenderer",
            {
                "enabled": True,
                "material": {
                    "uuid": material_uuid,
                    "name": display_name,
                    "type": "uuid",
                    "kind": "tc_material",
                },
                "cast_shadow": cast_shadow,
                "_override_material": False,
                "materials": [],
            },
        ),
    ]


def rigid_body(key: str, mass: float, inertia: list[float]) -> dict[str, Any]:
    return component(
        f"spider-{key}-body",
        "FEMRigidBodyComponent",
        {
            "enabled": True,
            "mass": mass,
            "inertia_diagonal": inertia,
            "linear_damping": 0.0,
            "angular_damping": 0.0,
        },
    )


def joint_components(
    key: str,
    axis: tuple[float, float, float],
    coordinate: float,
    origin: list[float],
    effort: float,
    origin_rotation: list[float] | None = None,
) -> list[dict[str, Any]]:
    return [
        *visual(key, SPHERE, [0.16, 0.16, 0.16], "joint"),
        component(
            f"spider-{key}-rotator",
            "RotatorComponent",
            {
                "enabled": True,
                "axis": list(axis),
                "coordinate": [coordinate, -85.0, 85.0],
                "origin_position": origin,
                # KinematicUnitComponent stores this internally as a
                # quaternion, but its serialized inspect contract is XYZ
                # Euler angles in degrees.
                "origin_rotation": origin_rotation or [0.0, 0.0, 0.0],
                "coordinate_scale": DEG_TO_RAD,
            },
        ),
        component(
            f"spider-{key}-motor",
            "FEMArticulationMotorComponent",
            {
                "enabled": True,
                "commanded_effort": 0.0,
                "maximum_effort": effort,
            },
        ),
        component(
            f"spider-{key}-servo",
            "FEMJointServoComponent",
            {
                "enabled": True,
                "position_control_enabled": True,
                "integral_control_enabled": False,
                "target_coordinate": coordinate,
                "target_velocity": 0.0,
                "position_gain": 120.0,
                "integral_gain": 0.0,
                "maximum_integral_effort": 10.0,
                "velocity_gain": 18.0,
                "feed_forward_effort": 0.0,
            },
        ),
    ]


def make_leg(
    label: str,
    key: str,
    x: float,
    y: float,
    side: float,
    yaw_degrees: float,
) -> dict[str, Any]:
    half_length = 0.35
    # The old spider layout used long, nearly horizontal thighs with the knees
    # well outside the body.  The lower links then fold back toward vertical.
    hip_angle = -55.0 * side
    knee_angle = 55.0 * side
    axis = (0.0, 1.0, 0.0)
    yaw_rotation = quaternion((0.0, 0.0, 1.0), yaw_degrees)
    foot = entity(
        f"{key}-foot-effector",
        f"{label} Foot Effector",
        [0.0, 0.0, -half_length],
        components=[
            *visual(f"{key}-foot", SPHERE, [0.24, 0.24, 0.24], "leg"),
            component(
                f"spider-{key}-foot-collider",
                "ColliderComponent",
                {
                    "enabled": True,
                    "collider_type": "Sphere",
                    "convex_hull_mesh_source": "Field",
                    "box_size": [0.24, 0.24, 0.24],
                    "convex_hull_mesh": {"type": "none"},
                    "collider_offset_enabled": False,
                    "collider_offset_position": [0.0, 0.0, 0.0],
                    "collider_offset_euler": [0.0, 0.0, 0.0],
                },
            ),
        ],
    )
    lower = entity(
        f"{key}-lower-leg",
        f"{label} Lower Leg",
        [0.0, 0.0, -half_length],
        components=[
            *visual(f"{key}-lower-leg", CUBE, [0.17, 0.17, 0.70], "leg"),
            rigid_body(f"{key}-lower-leg", 0.38, [0.018, 0.018, 0.003]),
        ],
        children=[foot],
    )
    knee_origin = [0.0, 0.0, -half_length]
    knee = entity(
        f"{key}-knee",
        f"{label} Knee",
        knee_origin,
        quaternion(axis, knee_angle),
        joint_components(f"{key}-knee", axis, knee_angle, knee_origin, 80.0),
        [lower],
    )
    upper = entity(
        f"{key}-upper-leg",
        f"{label} Upper Leg",
        [0.0, 0.0, -half_length],
        components=[
            *visual(f"{key}-upper-leg", CUBE, [0.19, 0.19, 0.70], "leg"),
            rigid_body(f"{key}-upper-leg", 0.42, [0.020, 0.020, 0.0035]),
        ],
        children=[knee],
    )
    hip_origin = [x, y, -0.10]
    return entity(
        f"{key}-hip",
        f"{label} Hip",
        hip_origin,
        quaternion_multiply(yaw_rotation, quaternion(axis, hip_angle)),
        joint_components(
            f"{key}-hip",
            axis,
            hip_angle,
            hip_origin,
            80.0,
            [0.0, 0.0, yaw_degrees],
        ),
        [upper],
    )


def make_arm(label: str, key: str, x: float) -> dict[str, Any]:
    half_length = 0.30
    axis = (1.0, 0.0, 0.0)
    shoulder_angle = -58.0
    elbow_angle = 72.0
    hand = entity(
        f"{key}-hand-effector",
        f"{label} Hand Effector",
        [0.0, 0.0, -half_length],
        components=visual(f"{key}-hand", SPHERE, [0.20, 0.20, 0.20], "arm"),
    )
    forearm = entity(
        f"{key}-forearm",
        f"{label} Forearm",
        [0.0, 0.0, -half_length],
        components=[
            *visual(f"{key}-forearm", CUBE, [0.15, 0.15, 0.60], "arm"),
            rigid_body(f"{key}-forearm", 0.28, [0.010, 0.010, 0.002]),
        ],
        children=[hand],
    )
    elbow_origin = [0.0, 0.0, -half_length]
    elbow = entity(
        f"{key}-elbow",
        f"{label} Elbow",
        elbow_origin,
        quaternion(axis, elbow_angle),
        joint_components(f"{key}-elbow", axis, elbow_angle, elbow_origin, 24.0),
        [forearm],
    )
    upper = entity(
        f"{key}-upper-arm",
        f"{label} Upper Arm",
        [0.0, 0.0, -half_length],
        components=[
            *visual(f"{key}-upper-arm", CUBE, [0.17, 0.17, 0.60], "arm"),
            rigid_body(f"{key}-upper-arm", 0.32, [0.012, 0.012, 0.0025]),
        ],
        children=[elbow],
    )
    shoulder_origin = [x, -0.92, 0.02]
    return entity(
        f"{key}-shoulder",
        f"{label} Shoulder",
        shoulder_origin,
        quaternion(axis, shoulder_angle),
        joint_components(
            f"{key}-shoulder", axis, shoulder_angle, shoulder_origin, 24.0
        ),
        [upper],
    )


def make_ground() -> dict[str, Any]:
    return entity(
        "ground",
        "Static Ground",
        [0.0, 0.0, -0.25],
        components=[
            *visual("ground", CUBE, [9.0, 9.0, 0.5], "ground", cast_shadow=False),
            component(
                "spider-ground-collider",
                "ColliderComponent",
                {
                    "enabled": True,
                    "collider_type": "Box",
                    "convex_hull_mesh_source": "Field",
                    "box_size": [9.0, 9.0, 0.5],
                    "convex_hull_mesh": {"type": "none"},
                    "collider_offset_enabled": False,
                    "collider_offset_position": [0.0, 0.0, 0.0],
                    "collider_offset_euler": [0.0, 0.0, 0.0],
                },
            ),
        ],
    )


def make_robot() -> dict[str, Any]:
    legs = [
        make_leg("Front Left", "front-left", -0.50, -0.85, -1.0, 40.0),
        make_leg("Front Right", "front-right", 0.50, -0.85, 1.0, -40.0),
        make_leg("Middle Left", "middle-left", -0.62, 0.0, -1.0, 0.0),
        make_leg("Middle Right", "middle-right", 0.62, 0.0, 1.0, 0.0),
        make_leg("Rear Left", "rear-left", -0.50, 0.85, -1.0, -40.0),
        make_leg("Rear Right", "rear-right", 0.50, 0.85, 1.0, 40.0),
    ]
    arms = [
        make_arm("Left", "left-arm", -0.26),
        make_arm("Right", "right-arm", 0.26),
    ]
    return entity(
        "robot-root",
        "Spider Body",
        [0.0, 0.0, 1.37],
        components=[
            *visual(
                "body-lower",
                CUBE,
                [1.28, 1.90, 0.30],
                "body",
                offset=[0.0, 0.0, -0.10],
            ),
            *visual(
                "body-upper",
                CUBE,
                [1.06, 1.60, 0.32],
                "body",
                offset=[0.0, 0.04, 0.20],
            ),
            component(
                "spider-fem-articulation",
                "FEMArticulationComponent",
                {"enabled": True, "base_mode": 1.0},
            ),
            rigid_body("body", 8.0, [1.20, 1.70, 2.00]),
            component(
                "spider-body-collider",
                "ColliderComponent",
                {
                    "enabled": True,
                    "collider_type": "Box",
                    "convex_hull_mesh_source": "Field",
                    "box_size": [1.28, 1.90, 0.62],
                    "convex_hull_mesh": {"type": "none"},
                    "collider_offset_enabled": False,
                    "collider_offset_position": [0.0, 0.0, 0.0],
                    "collider_offset_euler": [0.0, 0.0, 0.0],
                },
            ),
        ],
        children=[*legs, *arms],
    )


def make_light() -> dict[str, Any]:
    return entity(
        "key-light",
        "Directional Key Light",
        [5.0, -6.0, 11.0],
        [-0.2519347274, -0.8749107386, 0.3903870434, 0.1365944691],
        [
            component(
                "spider-key-light-component",
                "LightComponent",
                {
                    "enabled": True,
                    "light_type": "directional",
                    "color": [1.0, 0.86, 0.68],
                    "intensity": 1.55,
                    "shadows_enabled": True,
                    "shadows_bias": 0.001,
                    "shadows_normal_bias": 0.02,
                    "shadows_map_resolution": 1024.0,
                    "cascade_count": 3.0,
                    "max_distance": 50.0,
                    "split_lambda": 0.7,
                    "cascade_blend": True,
                },
            )
        ],
    )


def make_camera() -> dict[str, Any]:
    return entity(
        "camera",
        "Main Camera",
        [2.8, -6.4, 2.7],
        [-0.120279, -0.009709, 0.079871, 0.989474],
        [
            component(
                "spider-camera-component",
                "CameraComponent",
                {
                    "enabled": True,
                    "near_clip": 0.1,
                    "far_clip": 100.0,
                    "ortho_size": 5.0,
                    "fov_x_degrees": 60.0,
                    "fov_y_degrees": 48.0,
                    "fov_mode": "FixHorizontal",
                    "layer_mask": "0xffffffffffffffff",
                    "render_category_mask": "0xffffffffffffffff",
                },
            )
        ],
    )


def make_world() -> dict[str, Any]:
    return entity(
        "physics-world",
        "FEM Physics World",
        components=[
            component(
                "spider-physics-world-component",
                "FEMPhysicsWorldComponent",
                {
                    "enabled": True,
                    "gravity": [0.0, 0.0, -9.81],
                    "contact_friction_coefficient": 0.7,
                    "collision_layer_mask": "0xffffffffffffffff",
                    "adjacent_unit_collision_enabled": False,
                },
            )
        ],
    )


def build_scene() -> dict[str, Any]:
    background = [0.008, 0.012, 0.028, 1.0]
    return {
        "version": "1.0",
        "scene": {
            "uuid": "",
            "fixed_timestep": 0.002,
            "entities": [
                make_ground(),
                make_robot(),
                make_light(),
                make_camera(),
                make_world(),
            ],
            "extensions": {
                "render_mount": {
                    "pipeline_templates": [],
                    "viewport_configs": [
                        {
                            "name": "Main Viewport",
                            "display_name": "Main",
                            "render_target": {"name": "Main Target"},
                            "region": [0.0, 0.0, 1.0, 1.0],
                            "depth": 0.0,
                            "input_mode": "simple",
                            "block_input_in_editor": False,
                            "enabled": True,
                        }
                    ],
                    "render_target_configs": [
                        {
                            "name": "Main Target",
                            "camera_uuid": "spider-camera",
                            "dynamic_resolution": True,
                            "color_format": "rgba8",
                            "depth_format": "depth24",
                            "clear_color": background,
                            "clear_depth": 1.0,
                            "pipeline_name": "Default",
                            "layer_mask": 4294967295.0,
                            "enabled": True,
                        }
                    ],
                },
                "render_state": {
                    "background_color": background,
                    "lighting": {
                        "ambient_color": [0.30, 0.38, 0.58],
                        "ambient_intensity": 0.42,
                        "shadow_settings": {
                            "method": 1.0,
                            "softness": 1.4,
                            "bias": 0.001,
                        },
                    },
                    "skybox": {
                        "type": 1.0,
                        "color": background[:3],
                        "top_color": [0.12, 0.20, 0.42],
                        "bottom_color": [0.12, 0.08, 0.10],
                    },
                },
                "collision_world": {},
            },
            "flag_names": {},
            "layer_names": {},
            "metadata": {
                "termin": {
                    "editor": {
                        "entities_data": None,
                        "viewport_camera_name": "camera",
                    }
                }
            },
        },
    }


def serialized_scene() -> str:
    return json.dumps(build_scene(), indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail when Scenes/Main.scene differs from the generated model",
    )
    args = parser.parse_args()
    expected = serialized_scene()
    if args.check:
        if not SCENE_PATH.exists() or SCENE_PATH.read_text() != expected:
            print(f"{SCENE_PATH} is stale; run tools/generate_scene.py")
            return 1
        print(f"{SCENE_PATH} is up to date")
        return 0
    SCENE_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCENE_PATH.write_text(expected)
    print(f"wrote {SCENE_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
