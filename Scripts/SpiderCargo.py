"""Playable cargo controller for the Termin scene and its selected backend."""

from __future__ import annotations

import logging
import math

import numpy as np

from termin.base import Action, Key
from termin.geombase import Vec3
from termin.input import InputComponent
from termin.inspect import InspectField

from .SpiderPoseIK import LEG_LABELS
from .spider_ik_math import LegGeometry, hierarchical_leg_step, rotation_xyz

log = logging.getLogger(__name__)

TRIPODS = np.array([0, 1, 1, 0, 0, 1])
JOINT_NAMES = ("Coxa Yaw", "Hip Pitch", "Knee Pitch")
LIMITS = np.radians([65., 85., 85.])
DOCK_Y = -19.
STEP_DURATION = .72
LIFT = .15
RIDGES = ((-5.0, -7.5, 0., .14), (-7.5, -10., .14, .02),
          (-10., -12.5, .02, .14), (-12.5, -15., .14, 0.))


def course_height(x: float, y: float) -> float:
    if abs(x) <= 3.2:
        for start, end, low, high in RIDGES:
            if end <= y <= start:
                return low + (high - low) * (y - start) / (end - start)
    return 0.


def position(entity) -> np.ndarray:
    value = entity.transform.global_position
    return np.array([value.x, value.y, value.z])


def wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class SpiderCargoComponent(InputComponent):
    """Plan stepping targets and feed the scene's bounded joint servos."""

    component_category = "Spider"
    inspect_fields = {
        "status": InspectField(path="status", label="Run Status", kind="string",
                               read_only=True, is_serializable=False),
    }

    def __init__(self) -> None:
        super().__init__()
        self.speed = 0.
        self.heading = 0.
        self.status = "Settling"
        self.elapsed = 0.
        self._clock = 0.
        self._step_group = 0
        self._swing_time = None
        self._anchored = False
        self._dock_hold = 0.
        self._recover = False
        self._failed = False
        self._ik_error_duration = 0.

    def start(self) -> None:
        from termin.physics_fem import FEMPhysicsWorldComponent

        scene = self.entity.scene
        lookup = scene.find_entity_by_name
        builder = self.entity.get_python_component("SpiderBuilderComponent")
        self._body = lookup("Spider Body")
        self._camera = lookup("Main Camera")
        physics = lookup("FEM Physics World")
        self._world = physics.get_component(FEMPhysicsWorldComponent) if physics.valid() else None
        if not self._body.valid() or builder is None:
            raise RuntimeError("The cargo controller requires the generated Spider Body")
        self._feet = [lookup(f"{leg} Foot Contact") for leg in LEG_LABELS]
        self._tip_radius = float(builder.contact_tip_radius)
        self._servos = []
        self._rotators = []
        geometries = []
        for label in LEG_LABELS:
            joints = [lookup(f"{label} {name}") for name in JOINT_NAMES]
            rotators = [joint.get_tc_component("RotatorComponent") for joint in joints]
            servos = [joint.get_tc_component("FEMJointServoComponent") for joint in joints]
            self._rotators.append(rotators)
            self._servos.append(servos)
            geometries.append(LegGeometry(
                attachment=np.asarray(rotators[0].require_field("origin_position"), dtype=float),
                side=-1. if label.endswith("Left") else 1.,
                coxa_length=float(builder.coxa_length),
                femur_length=float(builder.femur_length),
                tibia_length=float(builder.tibia_length + builder.foot_radius),
            ))
        self._geometry = tuple(geometries)
        self._nominal = np.radians([[servo.require_field("target_coordinate") for servo in leg]
                                    for leg in self._servos])
        if self._camera.valid():
            self._camera_offset = position(self._camera)[:2] - position(self._body)[:2]

    def _read_angles(self) -> np.ndarray:
        return np.radians([[joint.require_field("coordinate")[0] for joint in leg]
                           for leg in self._rotators])

    def _apply_angles(self, angles: np.ndarray) -> None:
        for servos, targets in zip(self._servos, np.degrees(angles)):
            for servo, target in zip(servos, targets):
                servo.set_field("target_coordinate", float(target))

    def on_key(self, event) -> None:
        if self._failed or event.action != Action.PRESS.value:
            return
        if event.key == Key.R.value:
            self._recover = True
        elif self.status in ("Delivered", "Down", "Getting up"):
            return
        elif event.key == Key.W.value:
            self.speed = min(.30, self.speed + .05)
        elif event.key == Key.S.value:
            self.speed = max(0., self.speed - .05)
        elif event.key == Key.A.value:
            self.heading = wrap(self.heading + math.radians(12.))
        elif event.key == Key.D.value:
            self.heading = wrap(self.heading - math.radians(12.))
        elif event.key == Key.SPACE.value:
            self.speed = 0.
            self.heading = getattr(self, "_yaw", 0.)
        else:
            return
        event.handled = True

    def fixed_update(self, dt: float) -> None:
        if self._failed:
            return
        self._clock += dt
        if self._clock < .008:
            return
        dt, self._clock = self._clock, 0.
        if self._world is None or not self._world.telemetry.initialized:
            self.status = "Physics unavailable"
            self._failed = True
            log.error("Cargo run stopped: the scene physics world is not running. "
                      "Check the selected physics backend and its SDK libraries.")
            return
        self.elapsed += dt
        body = np.asarray(self._body.model_matrix()).reshape(4, 4)
        xy, z = body[:2, 3], body[2, 3]
        if self.status not in ("Down", "Getting up") and body[2, 2] < .53:
            self.status = "Down"
            self.speed = 0.
            self._anchored = False
            self._configure_recovery_servos(active=False)
            log.warning("Cargo spider fell at %.2f s", self.elapsed)
        if self.status in ("Down", "Getting up"):
            self._try_recovery(body)
        elif not self._anchored:
            if self.elapsed >= 1.:
                self._capture(body)
        else:
            self._advance(dt, body)
        if self._camera.valid():
            camera = position(self._camera)
            camera[:2] = xy + self._camera_offset
            self._camera.transform.set_global_position(Vec3(*camera))
        if self.status == "Parked" and abs(xy[0]) < 1.5 and abs(xy[1] - DOCK_Y) < 1.4 and z > 1.1:
            self._dock_hold += dt
            if self._dock_hold >= 1.:
                self.status = "Delivered"
                log.info("Cargo delivered after %.2f s", self.elapsed)
        else:
            self._dock_hold = 0.

    def _capture(self, body: np.ndarray) -> None:
        self._anchors = np.stack([position(foot) for foot in self._feet])
        self._base_goal = body[:2, 3].copy()
        self._yaw = math.atan2(body[1, 0], body[0, 0])
        self.heading = self._yaw
        self._home_feet = (self._anchors[:, :2] - self._base_goal) @ body[:2, :2]
        self._height = 1.33
        self._angles = self._read_angles()
        self._swing_time = None
        self._anchored = True
        self.status = "Parked"

    def _advance(self, dt: float, body: np.ndarray) -> None:
        if self.status == "Delivered":
            return
        moving = abs(wrap(self.heading - self._yaw)) > .01 or self.speed > 0.
        if self._swing_time is None and not moving:
            return
        if self._swing_time is None:
            self._swing_time = 0.
            self._swing_start = self._anchors.copy()
        self.status = "Walking"
        turn = np.clip(wrap(self.heading - self._yaw), -.20*dt, .20*dt)
        self._yaw = wrap(self._yaw + turn)
        rotation = rotation_xyz([0., 0., self._yaw])
        velocity = rotation[:2, :2] @ [0., -self.speed]
        self._base_goal += velocity * dt
        # Keep the trunk target within kinematic reach after a disturbed step.
        offset = self._base_goal - body[:2, 3]
        if np.linalg.norm(offset) > .14:
            self._base_goal = body[:2, 3] + offset * (.14/np.linalg.norm(offset))

        self._swing_time += dt
        mask = TRIPODS == self._step_group
        progress = min(1., self._swing_time / STEP_DURATION)
        transfer = np.clip((progress - .22) / .55, 0., 1.)
        blend = transfer**2 * (3 - 2*transfer)
        clearance = LIFT * min(1., progress/.22, (1-progress)/.23)
        preload_depth = .03 * np.clip((progress - .78)/.22, 0., 1.)
        ideal = self._base_goal + velocity * (.5*STEP_DURATION) + self._home_feet @ rotation[:2, :2].T
        targets = self._anchors.copy()
        targets[mask, :2] = (1-blend)*self._swing_start[mask, :2] + blend*ideal[mask]
        targets[mask, 2] = [course_height(x, y) + self._tip_radius + clearance - preload_depth
                            for x, y in targets[mask, :2]]
        level = min(course_height(x, y) for x, y in targets[:, :2])
        desired = np.array([*self._base_goal, self._height + level])
        local = (targets - desired) @ rotation
        # A swinging foot tracks the world target from the measured trunk pose.
        local[mask] = (targets[mask] - body[:3, 3]) @ body[:3, :3]
        self._angles, residual = hierarchical_leg_step(
            self._angles, local, self._geometry, self._nominal, damping=.03,
            posture_gain=.05, max_step=.045,
        )
        self._angles = np.clip(self._angles, -LIMITS, LIMITS)
        self._apply_angles(self._angles)
        self._ik_error_duration = self._ik_error_duration + dt if residual > .20 else 0.
        if self._ik_error_duration > .30:
            self._failed = True
            self.status = "IK stalled"
            log.error("Cargo gait stopped: IK residual %.3f m", residual)
        elif progress >= 1.:
            feet = np.stack([position(foot) for foot in self._feet])
            contact = np.array([foot[2] - self._tip_radius - course_height(*foot[:2]) for foot in feet])
            if np.all(contact[mask] <= .035):
                self._anchors[mask] = feet[mask]
                self._step_group = 1-self._step_group
                self._swing_time = None
                if not moving:
                    self.status = "Parked"
            elif self._swing_time > STEP_DURATION + .7:
                self.speed = 0.
                self.heading = self._yaw
                self._failed = True
                self.status = "Touchdown stalled"
                log.error("Cargo gait stopped: expected ground under %s, foot positions %s",
                          targets[mask].round(3), feet[mask].round(3))

    def _configure_recovery_servos(self, active: bool) -> None:
        for leg in self._servos:
            for servo in leg:
                servo.set_field("position_control_enabled", active)
                servo.set_field("velocity_gain", 10. if active else 4.)

    def _try_recovery(self, body: np.ndarray) -> None:
        if self._recover and self.status == "Down":
            self.status = "Getting up"
            self._recovery_pose = self._read_angles()
            self._recovery_start = self.elapsed
            self._configure_recovery_servos(active=True)
        self._recover = False
        if self.status != "Getting up":
            return
        elapsed = self.elapsed - self._recovery_start
        u = min(elapsed / 1.4, 1.)
        self._apply_angles(self._recovery_pose + (self._nominal - self._recovery_pose)*u*u*(3 - 2*u))
        if body[2, 2] > .94 and body[2, 3] > 1.23 and elapsed > 1.5:
            self._capture(body)
        elif elapsed > 5.:
            self.status = "Down"
            log.warning("Cargo spider could not regain its stance")
