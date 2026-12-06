"""Parametric scene builder for the spider robot morphology."""

from __future__ import annotations

import logging
import math
from typing import Any

from termin.geombase import Vec3
from termin.inspect import InspectField
from termin.materials import TcMaterial
from termin.mesh import TcMesh
from termin.scene import PythonComponent


log = logging.getLogger(__name__)

ROBOT_ENTITY_NAME = "Spider Body"
DEG_TO_RAD = "0.017453292519943295"
LEG_SERVO_GAINS = (720., 32.4)


def _rebuild_button(component: "SpiderBuilderComponent") -> None:
    component.rebuild_spider()


class SpiderBuilderComponent(PythonComponent):
    """Own and rebuild one complete parametric spider below this entity."""

    component_category = "Spider"

    inspect_fields = {
        "body_length": InspectField(
            path="body_length", label="Body Length", kind="float", min=0.5, step=0.05
        ),
        "body_width": InspectField(
            path="body_width", label="Body Width", kind="float", min=0.4, step=0.05
        ),
        "body_height": InspectField(
            path="body_height", label="Body Height", kind="float", min=0.2, step=0.02
        ),
        "body_mass": InspectField(
            path="body_mass", label="Body Mass", kind="float", min=0.1, step=0.5
        ),
        "coxa_length": InspectField(
            path="coxa_length", label="Coxa Length", kind="float", min=0.05, step=0.02
        ),
        "femur_length": InspectField(
            path="femur_length", label="Femur Length", kind="float", min=0.1, step=0.05
        ),
        "tibia_length": InspectField(
            path="tibia_length", label="Tibia Length", kind="float", min=0.1, step=0.05
        ),
        "leg_thickness": InspectField(
            path="leg_thickness", label="Leg Thickness", kind="float", min=0.03, step=0.01
        ),
        "foot_radius": InspectField(
            path="foot_radius", label="Foot Radius", kind="float", min=0.02, step=0.01
        ),
        "contact_tip_radius": InspectField(
            path="contact_tip_radius",
            label="Contact Tip Radius",
            kind="float",
            min=0.005,
            step=0.005,
        ),
        "arm_length": InspectField(
            path="arm_length", label="Arm Link Length", kind="float", min=0.1, step=0.05
        ),
        "Rebuild Spider": InspectField(
            label="Rebuild Spider",
            kind="button",
            action=_rebuild_button,
            is_serializable=False,
        ),
    }

    def __init__(
        self,
        body_length: float = 1.90,
        body_width: float = 1.28,
        body_height: float = 0.62,
        body_mass: float = 8.0,
        coxa_length: float = 0.28,
        femur_length: float = 0.70,
        tibia_length: float = 0.70,
        leg_thickness: float = 0.17,
        foot_radius: float = 0.12,
        contact_tip_radius: float = 0.025,
        arm_length: float = 0.60,
    ) -> None:
        super().__init__(enabled=True)
        self.body_length = body_length
        self.body_width = body_width
        self.body_height = body_height
        self.body_mass = body_mass
        self.coxa_length = coxa_length
        self.femur_length = femur_length
        self.tibia_length = tibia_length
        self.leg_thickness = leg_thickness
        self.foot_radius = foot_radius
        self.contact_tip_radius = contact_tip_radius
        self.arm_length = arm_length

    def start(self) -> None:
        super().start()
        if not any(child.name == ROBOT_ENTITY_NAME for child in self.entity.children()):
            self.rebuild_spider()

    def rebuild_spider(self) -> None:
        """Atomically replace the generated robot subtree owned by this component."""
        self._validate_parameters()
        self.entity.destroy_children()
        self._make_robot()
        log.info(
            "Spider rebuilt: body=%.2fx%.2fx%.2f, leg links=%.2f/%.2f/%.2f",
            self.body_width,
            self.body_length,
            self.body_height,
            self.coxa_length,
            self.femur_length,
            self.tibia_length,
        )

    def _validate_parameters(self) -> None:
        values = {
            "body_length": self.body_length,
            "body_width": self.body_width,
            "body_height": self.body_height,
            "body_mass": self.body_mass,
            "coxa_length": self.coxa_length,
            "femur_length": self.femur_length,
            "tibia_length": self.tibia_length,
            "leg_thickness": self.leg_thickness,
            "foot_radius": self.foot_radius,
            "contact_tip_radius": self.contact_tip_radius,
            "arm_length": self.arm_length,
        }
        invalid = [name for name, value in values.items() if not math.isfinite(value) or value <= 0.0]
        if invalid:
            message = f"Spider dimensions must be finite and positive: {', '.join(invalid)}"
            log.error(message)
            raise ValueError(message)
        if self.body_length <= self.body_width:
            log.warning("Spider body is not longitudinal: length <= width")

    def _make_robot(self):
        hip_pitch = 55.0
        knee_pitch = -55.0
        hip_drop = min(0.10, self.body_height * 0.25)
        initial_foot_bottom = 0.05
        body_z = (
            initial_foot_bottom
            + self.foot_radius
            + self.contact_tip_radius
            + hip_drop
            + self.femur_length * math.cos(math.radians(hip_pitch))
            + self.tibia_length
        )

        body = self.entity.create_child(name=ROBOT_ENTITY_NAME)
        body.transform.set_local_position(Vec3(0.0, 0.0, body_z))
        shell_scale = [self.body_width, self.body_length, self.body_height]
        self._add_visual(body, "SpiderKeel", shell_scale, "Joint", key="body-lower")
        for label, mesh, material, key in (
            ("Dorsal Plates", "SpiderCarapace", "Carapace", "body-upper"),
            ("Sensor Bezels and Guards", "SpiderAmberTrim", "Amber", "body-trim"),
            ("Optical Array", "SpiderOptics", "OpticalGlass", "body-optics"),
        ):
            panel = body.create_child(name=label)
            self._add_visual(panel, mesh, shell_scale, material, key=key)
        self._add_component(
            body,
            "FEMArticulationComponent",
            {"enabled": True, "base_mode": 1.0},
            "body-articulation",
        )
        self._add_rigid_body(
            body,
            self.body_mass,
            self._box_inertia(
                self.body_mass, self.body_width, self.body_length, self.body_height
            ),
            "body",
        )
        self._add_component(
            body,
            "ColliderComponent",
            {
                "enabled": True,
                "collider_type": "Box",
                "convex_hull_mesh_source": "Field",
                "box_size": [self.body_width, self.body_length, self.body_height],
                "convex_hull_mesh": {"type": "none"},
                "collider_offset_enabled": False,
                "collider_offset_position": [0.0, 0.0, 0.0],
                "collider_offset_euler": [0.0, 0.0, 0.0],
            },
            "body-collider",
        )

        front_y = -self.body_length * 0.45
        rear_y = self.body_length * 0.45
        corner_x = self.body_width * 0.39
        middle_x = self.body_width * 0.485
        leg_specs = [
            ("Front Left", "front-left", -corner_x, front_y, -1.0, 40.0),
            ("Front Right", "front-right", corner_x, front_y, 1.0, -40.0),
            ("Middle Left", "middle-left", -middle_x, 0.0, -1.0, 0.0),
            ("Middle Right", "middle-right", middle_x, 0.0, 1.0, 0.0),
            ("Rear Left", "rear-left", -corner_x, rear_y, -1.0, -40.0),
            ("Rear Right", "rear-right", corner_x, rear_y, 1.0, 40.0),
        ]
        for label, key, x, y, side, yaw in leg_specs:
            self._make_leg(body, label, key, x, y, -hip_drop, side, yaw, hip_pitch, knee_pitch)

        shoulder_y = -self.body_length * 0.485
        shoulder_x = self.body_width * 0.20
        self._make_arm(body, "Left", "left-arm", -shoulder_x, shoulder_y)
        self._make_arm(body, "Right", "right-arm", shoulder_x, shoulder_y)
        return body

    def _make_leg(
        self,
        body,
        label: str,
        key: str,
        x: float,
        y: float,
        z: float,
        side: float,
        yaw: float,
        hip_pitch: float,
        knee_pitch: float,
    ) -> None:
        coxa = self._make_joint(
            body,
            f"{label} Coxa Yaw",
            f"{key}-coxa-yaw",
            [x, y, z],
            [0.0, 0.0, 1.0],
            yaw,
            [-110.0, 110.0],
            80.0,
            LEG_SERVO_GAINS,
        )
        coxa_link = coxa.create_child(name=f"{label} Coxa Link")
        coxa_link.transform.set_local_position(Vec3(side * self.coxa_length * 0.5, 0.0, 0.0))
        self._add_visual(
            coxa_link,
            "SpiderCoupling",
            [self.coxa_length, self.leg_thickness, self.leg_thickness],
            "Leg",
            key=f"{key}-coxa-link",
        )
        self._add_rigid_body(
            coxa_link,
            0.22,
            self._box_inertia(0.22, self.coxa_length, self.leg_thickness, self.leg_thickness),
            f"{key}-coxa-link",
        )

        hip = self._make_joint(
            coxa_link,
            f"{label} Hip Pitch",
            f"{key}-hip-pitch",
            [side * self.coxa_length * 0.5, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            -hip_pitch * side,
            [-145.0, 145.0],
            80.0,
            LEG_SERVO_GAINS,
        )
        femur = hip.create_child(name=f"{label} Femur")
        femur.transform.set_local_position(Vec3(0.0, 0.0, -self.femur_length * 0.5))
        self._add_visual(
            femur,
            "SpiderThigh",
            [self.leg_thickness * 1.12, self.leg_thickness * 1.12, self.femur_length],
            "Leg",
            key=f"{key}-femur",
        )
        self._add_rigid_body(
            femur,
            0.42,
            self._box_inertia(0.42, self.leg_thickness, self.leg_thickness, self.femur_length),
            f"{key}-femur",
        )

        knee = self._make_joint(
            femur,
            f"{label} Knee Pitch",
            f"{key}-knee-pitch",
            [0.0, 0.0, -self.femur_length * 0.5],
            [0.0, 1.0, 0.0],
            hip_pitch * side,
            [-150.0, 0.0] if side < 0 else [0.0, 150.0],
            80.0,
            LEG_SERVO_GAINS,
        )
        tibia = knee.create_child(name=f"{label} Tibia")
        tibia.transform.set_local_position(Vec3(0.0, 0.0, -self.tibia_length * 0.5))
        self._add_visual(
            tibia,
            "SpiderShank",
            [self.leg_thickness, self.leg_thickness, self.tibia_length],
            "Leg",
            key=f"{key}-tibia",
        )
        self._add_rigid_body(
            tibia,
            0.38,
            self._box_inertia(0.38, self.leg_thickness, self.leg_thickness, self.tibia_length),
            f"{key}-tibia",
        )

        foot = tibia.create_child(name=f"{label} Foot Effector")
        foot.transform.set_local_position(Vec3(0.0, 0.0, -self.tibia_length * 0.5))
        diameter = self.foot_radius * 2.0
        self._add_visual(
            foot,
            "SpiderSole",
            [diameter, diameter, diameter],
            "Joint",
            key=f"{key}-foot",
        )

        contact = foot.create_child(name=f"{label} Foot Contact")
        contact.transform.set_local_position(Vec3(0.0, 0.0, -self.foot_radius))
        contact_diameter = self.contact_tip_radius * 2.0
        self._add_visual(
            contact,
            "Sphere",
            [contact_diameter, contact_diameter, contact_diameter],
            "Joint",
            key=f"{key}-foot-contact",
        )
        self._add_component(
            contact,
            "ColliderComponent",
            {
                "enabled": True,
                "collider_type": "Sphere",
                "convex_hull_mesh_source": "Field",
                "box_size": [
                    contact_diameter,
                    contact_diameter,
                    contact_diameter,
                ],
                "convex_hull_mesh": {"type": "none"},
                "collider_offset_enabled": False,
                "collider_offset_position": [0.0, 0.0, 0.0],
                "collider_offset_euler": [0.0, 0.0, 0.0],
            },
            f"{key}-foot-contact-collider",
        )

    def _make_arm(self, body, label: str, key: str, x: float, y: float) -> None:
        shoulder = self._make_joint(
            body,
            f"{label} Shoulder",
            f"{key}-shoulder",
            [x, y, self.body_height * 0.03],
            [1.0, 0.0, 0.0],
            -70.0,
            [-85.0, 85.0],
            24.0,
        )
        upper = shoulder.create_child(name=f"{label} Upper Arm")
        upper.transform.set_local_position(Vec3(0.0, 0.0, -self.arm_length * 0.5))
        self._add_visual(
            upper,
            "SpiderManipulator",
            [self.leg_thickness, self.leg_thickness, self.arm_length],
            "Arm",
            key=f"{key}-upper",
        )
        self._add_rigid_body(
            upper,
            0.32,
            self._box_inertia(0.32, self.leg_thickness, self.leg_thickness, self.arm_length),
            f"{key}-upper",
        )
        elbow = self._make_joint(
            upper,
            f"{label} Elbow",
            f"{key}-elbow",
            [0.0, 0.0, -self.arm_length * 0.5],
            [1.0, 0.0, 0.0],
            -55.0,
            [-85.0, 85.0],
            24.0,
        )
        forearm = elbow.create_child(name=f"{label} Forearm")
        forearm.transform.set_local_position(Vec3(0.0, 0.0, -self.arm_length * 0.5))
        self._add_visual(
            forearm,
            "SpiderManipulator",
            [self.leg_thickness * 0.88, self.leg_thickness * 0.88, self.arm_length],
            "Arm",
            key=f"{key}-forearm",
        )
        self._add_rigid_body(
            forearm,
            0.28,
            self._box_inertia(0.28, self.leg_thickness, self.leg_thickness, self.arm_length),
            f"{key}-forearm",
        )
        hand = forearm.create_child(name=f"{label} Hand Effector")
        hand.transform.set_local_position(Vec3(0.0, 0.0, -self.arm_length * 0.5))
        self._add_visual(
            hand,
            "SpiderPincer",
            [0.20, 0.20, 0.20],
            "Arm",
            key=f"{key}-hand",
        )

    def _make_joint(
        self,
        parent,
        name: str,
        key: str,
        origin: list[float],
        axis: list[float],
        coordinate: float,
        limits: list[float],
        effort: float,
        servo_gains: tuple[float, float] = (120., 18.),
    ):
        joint = parent.create_child(name=name)
        joint.transform.set_local_position(Vec3(*origin))
        # The bearing is modeled along local Z. Align its axle with the rotator.
        bearing_euler = [-90.0 * axis[1], 90.0 * axis[0], 0.0]
        self._add_visual(joint, "SpiderBearing", [0.16] * 3, "Joint", key=key,
                         euler=bearing_euler)
        self._add_component(
            joint,
            "RotatorComponent",
            {
                "enabled": True,
                "axis": axis,
                "coordinate": [coordinate, limits[0], limits[1]],
                "origin_position": origin,
                "origin_rotation": [0.0, 0.0, 0.0],
                "coordinate_scale": DEG_TO_RAD,
            },
            f"{key}-rotator",
        )
        self._add_component(
            joint,
            "FEMJointLimitComponent",
            {"enabled": True, "minimum_enabled": True, "minimum_coordinate": limits[0],
             "maximum_enabled": True, "maximum_coordinate": limits[1]},
            f"{key}-limit",
        )
        self._add_component(
            joint,
            "FEMArticulationMotorComponent",
            {"enabled": True, "commanded_effort": 0.0, "maximum_effort": effort},
            f"{key}-motor",
        )
        self._add_component(
            joint,
            "FEMJointServoComponent",
            {
                "enabled": True,
                "position_control_enabled": True,
                "integral_control_enabled": False,
                "target_coordinate": coordinate,
                "target_velocity": 0.0,
                "position_gain": servo_gains[0],
                "integral_gain": 0.0,
                "maximum_integral_effort": 10.0,
                "velocity_gain": servo_gains[1],
                "feed_forward_effort": 0.0,
            },
            f"{key}-servo",
        )
        return joint

    def _add_visual(
        self,
        entity,
        mesh_name: str,
        scale: list[float],
        material_name: str,
        *,
        key: str,
        euler: list[float] | None = None,
    ) -> None:
        mesh = entity.add_component_by_name("MeshComponent")
        mesh.source_id = f"spider-{key}-mesh"
        mesh.set_field("mesh", TcMesh.from_name(mesh_name))
        mesh.set_field("mesh_offset_enabled", True)
        mesh.set_field("mesh_offset_position", [0.0, 0.0, 0.0])
        mesh.set_field("mesh_offset_euler", euler or [0.0, 0.0, 0.0])
        mesh.set_field("mesh_offset_scale", scale)

        renderer = entity.add_component_by_name("MeshRenderer")
        renderer.source_id = f"spider-{key}-renderer"
        renderer.set_field("material", TcMaterial.from_name(material_name))
        renderer.set_field("cast_shadow", True)

    def _add_rigid_body(
        self, entity, mass: float, inertia: list[float], key: str
    ) -> None:
        self._add_component(
            entity,
            "FEMRigidBodyComponent",
            {
                "enabled": True,
                "mass": mass,
                "inertia_diagonal": inertia,
                "linear_damping": 0.0,
                "angular_damping": 0.0,
            },
            f"{key}-body",
        )

    def _add_component(
        self, entity, type_name: str, data: dict[str, Any], key: str
    ):
        component = entity.add_component_by_name(type_name)
        component.source_id = f"spider-{key}"
        component.deserialize_data(data, self.entity.scene)
        return component

    @staticmethod
    def _box_inertia(mass: float, x: float, y: float, z: float) -> list[float]:
        factor = mass / 12.0
        return [
            factor * (y * y + z * z),
            factor * (x * x + z * z),
            factor * (x * x + y * y),
        ]
