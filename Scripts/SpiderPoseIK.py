"""Hierarchical stance IK that moves the spider body over six planted feet."""

from __future__ import annotations

import logging
import math
import time

import numpy as np

from termin.geombase import Vec3
from termin.inspect import InspectField
from termin.scene import PythonComponent

from .SpiderBuilder import ROBOT_ENTITY_NAME, SpiderBuilderComponent
from .spider_ik_math import LegGeometry, hierarchical_leg_step, rotation_xyz


log = logging.getLogger(__name__)

LEG_LABELS = (
    "Front Left",
    "Front Right",
    "Middle Left",
    "Middle Right",
    "Rear Left",
    "Rear Right",
)


def _capture_button(component: "SpiderPoseIKComponent") -> None:
    component.capture_stance()


class SpiderPoseIKComponent(PythonComponent):
    """Maintain six world-space foot anchors while commanding a body pose."""

    component_category = "Spider"

    inspect_fields = {
        "control_enabled": InspectField(
            path="control_enabled", label="Control Enabled", kind="bool"
        ),
        "demo_enabled": InspectField(
            path="demo_enabled", label="Demo Sway", kind="bool"
        ),
        "target_offset": InspectField(
            path="target_offset", label="Body Offset", kind="vec3"
        ),
        "target_rotation_degrees": InspectField(
            path="target_rotation_degrees", label="Body Rotation", kind="vec3"
        ),
        "ik_rate_hz": InspectField(
            path="ik_rate_hz", label="IK Rate", kind="float", min=1.0, max=200.0, step=1.0
        ),
        "settle_time": InspectField(
            path="settle_time", label="Stance Settle Time", kind="float", min=0.0, max=10.0, step=0.1
        ),
        "damping": InspectField(
            path="damping", label="IK Damping", kind="float", min=0.0001, max=1.0, step=0.001
        ),
        "last_foot_error": InspectField(
            path="last_foot_error",
            label="Foot Error",
            kind="float",
            read_only=True,
            is_serializable=False,
        ),
        "Capture Stance": InspectField(
            label="Capture Stance",
            kind="button",
            action=_capture_button,
            is_serializable=False,
        ),
    }

    def __init__(
        self,
        control_enabled: bool = True,
        demo_enabled: bool = True,
        target_offset: Vec3 | None = None,
        target_rotation_degrees: Vec3 | None = None,
        ik_rate_hz: float = 50.0,
        settle_time: float = 5.0,
        damping: float = 0.025,
    ) -> None:
        super().__init__(enabled=True)
        self.control_enabled = control_enabled
        self.demo_enabled = demo_enabled
        self.target_offset = target_offset or Vec3(0.0, 0.0, 0.0)
        self.target_rotation_degrees = target_rotation_degrees or Vec3(0.0, 0.0, 0.0)
        self.ik_rate_hz = ik_rate_hz
        self.settle_time = settle_time
        self.damping = damping
        self.last_foot_error = 0.0

        self._elapsed = 0.0
        self._control_accumulator = 0.0
        self._captured = False
        self._body = None
        self._base_position = np.zeros(3)
        self._base_rotation = np.eye(3)
        self._anchors = np.zeros((6, 3))
        self._coordinates = np.zeros((6, 3))
        self._nominal_coordinates = np.zeros((6, 3))
        self._geometries: tuple[LegGeometry, ...] = ()
        self._servos: list[tuple[object, object, object]] = []
        self._last_residual_warning_time = -math.inf

    def start(self) -> None:
        super().start()
        self._elapsed = 0.0
        self._control_accumulator = 0.0
        self._captured = False
        self._last_residual_warning_time = -math.inf

    def update(self, dt: float) -> None:
        if not self.control_enabled:
            return
        if not math.isfinite(dt) or dt <= 0.0:
            log.error("SpiderPoseIK received invalid dt=%s", dt)
            self.control_enabled = False
            return

        self._elapsed += dt
        if not self._captured:
            if self._elapsed >= max(float(self.settle_time), 0.0):
                self.capture_stance()
            return

        rate = max(float(self.ik_rate_hz), 1.0)
        interval = 1.0 / rate
        self._control_accumulator += dt
        if self._control_accumulator < interval:
            return
        self._control_accumulator %= interval
        self._solve_once()

    def capture_stance(self) -> None:
        scene = self.entity.scene
        builder = self.entity.get_python_component("SpiderBuilderComponent")
        if builder is None or not isinstance(builder, SpiderBuilderComponent):
            raise RuntimeError("SpiderPoseIKComponent requires SpiderBuilderComponent")

        entities = {entity.name: entity for entity in scene.get_all_entities()}
        body = entities.get(ROBOT_ENTITY_NAME)
        if body is None:
            raise RuntimeError("Spider Body was not found")

        body_matrix = np.asarray(body.model_matrix(), dtype=float).reshape(4, 4)
        self._body = body
        self._base_rotation = body_matrix[:3, :3].copy()
        self._base_position = body_matrix[:3, 3].copy()

        coordinates = []
        anchors = []
        geometries = []
        servos = []
        for label in LEG_LABELS:
            coxa = entities[f"{label} Coxa Yaw"]
            hip = entities[f"{label} Hip Pitch"]
            knee = entities[f"{label} Knee Pitch"]
            foot_contact = entities[f"{label} Foot Contact"]
            joint_entities = (coxa, hip, knee)
            joint_coordinates = []
            joint_servos = []
            for joint in joint_entities:
                rotator = joint.get_tc_component("RotatorComponent")
                servo = joint.get_tc_component("FEMJointServoComponent")
                if rotator is None or servo is None:
                    raise RuntimeError(f"Incomplete joint components on {joint.name}")
                joint_coordinates.append(self._bounded_value(rotator.get_field("coordinate")))
                joint_servos.append(servo)

            origin = np.asarray(
                coxa.get_tc_component("RotatorComponent").get_field("origin_position"),
                dtype=float,
            )
            side = -1.0 if "Left" in label else 1.0
            coordinates.append(np.radians(joint_coordinates))
            anchors.append(self._position(foot_contact))
            geometries.append(
                LegGeometry(
                    attachment=origin,
                    side=side,
                    coxa_length=float(builder.coxa_length),
                    femur_length=float(builder.femur_length),
                    tibia_length=float(builder.tibia_length + builder.foot_radius),
                )
            )
            servos.append(tuple(joint_servos))

        self._coordinates = np.asarray(coordinates, dtype=float)
        self._nominal_coordinates = self._coordinates.copy()
        self._anchors = np.asarray(anchors, dtype=float)
        self._geometries = tuple(geometries)
        self._servos = servos
        self._control_accumulator = 0.0
        self._elapsed = 0.0
        self._captured = True
        log.info("Spider stance captured with six foot anchors")

    def _solve_once(self) -> None:
        phase = 2.0 * math.pi * 0.12 * self._elapsed
        demo_offset = np.zeros(3)
        demo_rotation = np.zeros(3)
        if self.demo_enabled:
            demo_offset = np.array(
                [
                    0.02 * math.sin(phase),
                    0.02 * math.sin(phase * 0.5),
                    0.01 * (1.0 - math.cos(phase)),
                ]
            )
            demo_rotation = np.radians(
                [
                    0.5 * math.sin(phase),
                    0.5 * (1.0 - math.cos(phase * 0.5)),
                    0.3 * math.sin(phase * 0.7),
                ]
            )

        local_offset = self._vec3(self.target_offset) + demo_offset
        local_rotation = np.radians(self._vec3(self.target_rotation_degrees)) + demo_rotation
        desired_position = self._base_position + self._base_rotation @ local_offset
        desired_rotation = self._base_rotation @ rotation_xyz(local_rotation)
        targets = np.asarray(
            [desired_rotation.T @ (anchor - desired_position) for anchor in self._anchors]
        )

        self._coordinates, self.last_foot_error = hierarchical_leg_step(
            self._coordinates,
            targets,
            self._geometries,
            self._nominal_coordinates,
            damping=max(float(self.damping), 1.0e-4),
            posture_gain=0.08,
            max_step=math.radians(0.5),
        )

        limits = np.radians(np.array([[-65.0, 65.0], [-85.0, 85.0], [-85.0, 85.0]]))
        self._coordinates = np.clip(self._coordinates, limits[:, 0], limits[:, 1])
        for leg_index, leg_servos in enumerate(self._servos):
            for joint_index, servo in enumerate(leg_servos):
                servo.set_field(
                    "target_coordinate",
                    float(math.degrees(self._coordinates[leg_index, joint_index])),
                )

        warning_time = time.monotonic()
        if (
            self.last_foot_error > 0.04
            and warning_time - self._last_residual_warning_time >= 2.0
        ):
            log.warning(
                "Spider stance IK residual is %.4f m; requested body pose may be unreachable",
                self.last_foot_error,
            )
            self._last_residual_warning_time = warning_time

    @staticmethod
    def _position(entity) -> np.ndarray:
        position = entity.transform.global_position
        return np.array([position.x, position.y, position.z], dtype=float)

    @staticmethod
    def _vec3(value) -> np.ndarray:
        if hasattr(value, "x"):
            return np.array([value.x, value.y, value.z], dtype=float)
        return np.asarray(value, dtype=float)

    @staticmethod
    def _bounded_value(value) -> float:
        if isinstance(value, (list, tuple)):
            return float(value[0])
        return float(value)
