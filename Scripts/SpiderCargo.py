"""Playable cargo controller for the Termin scene and its selected backend."""

from __future__ import annotations

import logging
import math

import numpy as np

from termin.base import Action, Key, MouseButton
from termin.geombase import Pose3, Quat, Ray3, Vec3
from termin.input import InputComponent
from termin.inspect import InspectField

from .spider_leg_kinematics import LEG_LABELS, SpiderLegKinematics, robot_parts
from .spider_gait import LIFT_END, TRANSFER_END, LedgeStep, NoReachableLanding, plan_ledge_step
from .spider_ik_math import hierarchical_leg_step, rotation_xyz
from .spider_recovery import SpiderRecovery

log = logging.getLogger(__name__)

TRIPODS = np.array([0, 1, 1, 0, 0, 1])
JOINT_NAMES = ("Coxa Yaw", "Hip Pitch", "Knee Pitch")
DOCK_Y = -19.
MAX_SPEED = 1.15
SPRINT_PACE = 1.65
SPEED_INCREMENT = .15
TURN_TAP = math.radians(5.)
MAX_HEADING_LEAD = math.radians(25.)
TARGET_TURN_RATE = math.radians(65.)
GAIT_TURN_RATE = .20  # radians/s
NORMAL_PACE = .55
FAST_PACE = .85
NORMAL_STEP_DURATION = .72
FAST_STEP_DURATION = .48
CAMERA_DRAG_ANGLE = math.radians(.3)  # radians per pixel
CLIMB_PACE = .17
CLIMB_STEP_DURATION = .50
CLIMB_ORDER = (0, 1, 4, 5, 2, 3)
LIFT = .15
LEDGE_DURATION_SCALE = 1.4
GAIT_STALLED = ("IK stalled", "Touchdown stalled")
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
        "computer_controlled": InspectField(path="computer_controlled", label="Computer Controlled", kind="bool"),
        "speed_limit": InspectField(path="speed_limit", label="Maximum pace (m/s)", kind="float",
                                    min=0., max=SPRINT_PACE, step=.05),
        "delivery_enabled": InspectField(path="delivery_enabled", label="Delivery objective", kind="bool"),
        "status": InspectField(path="status", label="Run Status", kind="string",
                               read_only=True, is_serializable=False),
    }

    def __init__(self) -> None:
        super().__init__()
        self.speed_limit = MAX_SPEED
        self.computer_controlled = False
        self.delivery_enabled = True
        self.race_finished = False
        self.speed = 0.
        self.heading = 0.
        self._last_turn_time = 0.
        self.status = "Settling"
        self.elapsed = 0.
        self._clock = 0.
        self._orbit_drag = False
        self._camera_offset = None
        self._step_group = 0
        self._swing_time = None
        self._climb_held = False
        self._climb_step = False
        self._climb_index = 0
        self._downhill = False
        self._foot_supports = [None] * len(LEG_LABELS)
        self._anchored = False
        self._dock_hold = 0.
        self._recovery_requested = False
        self._ik_error_duration = 0.

    def start(self) -> None:
        from termin.physics_fem import FEMPhysicsWorldComponent

        scene = self.entity.scene
        lookup = scene.find_entity_by_name
        builder = self.entity.get_python_component("SpiderBuilderComponent")
        # A race can contain several identically named robot subtrees.
        parts = robot_parts(self.entity)
        self._body = parts["Spider Body"]
        self._camera = None if self.computer_controlled else lookup("Main Camera")
        self._heading_marker = None if self.computer_controlled else lookup("Target heading")
        delivery_pad = lookup("Delivery pad")
        self._dock = position(delivery_pad)[:2] if delivery_pad is not None else np.array([0., DOCK_Y])
        if not self.delivery_enabled:
            self._dock = None
        terrain = lookup("Walkable Terrain")
        self._terrain_world = None
        self._terrain_colliders = set()
        self._climb_colliders = None
        if terrain is not None:
            from termin.colliders.collider_component import ColliderComponent
            from termin.collision import CollisionWorld

            self._terrain_world = CollisionWorld.from_scene(scene)
            surfaces = (entity.get_component(ColliderComponent) for entity in terrain.children())
            self._terrain_colliders = {surface.attached_collider for surface in surfaces if surface is not None}
        physics = lookup("FEM Physics World")
        self._world = physics.get_component(FEMPhysicsWorldComponent) if physics.valid() else None
        if not self._body.valid() or builder is None:
            raise RuntimeError("The cargo controller requires the generated Spider Body")
        body = np.asarray(self._body.model_matrix()).reshape(4, 4)
        self._forward_heading = math.atan2(-body[0, 1], body[1, 1])
        self.heading = self._forward_heading
        self._feet = [parts[f"{leg} Foot Contact"] for leg in LEG_LABELS]
        self._tip_radius = float(builder.contact_tip_radius)
        self._servos = []
        self._rotators = []
        for label in LEG_LABELS:
            joints = [parts[f"{label} {name}"] for name in JOINT_NAMES]
            rotators = [joint.get_tc_component("RotatorComponent") for joint in joints]
            servos = [joint.get_tc_component("FEMJointServoComponent") for joint in joints]
            self._rotators.append(rotators)
            self._servos.append(servos)
        self._limits = np.radians([[joint.require_field("coordinate")[1:] for joint in leg]
                                   for leg in self._rotators])
        self._nominal = np.radians([[servo.require_field("target_coordinate") for servo in leg]
                                    for leg in self._servos])
        arms = [parts[f"{side} {joint}"] for side in ("Left", "Right")
                for joint in ("Shoulder", "Elbow")]
        self._recovery = SpiderRecovery(
            [servo for leg in self._servos for servo in leg]
            + [joint.get_tc_component("FEMJointServoComponent") for joint in arms],
            [rotator for leg in self._rotators for rotator in leg]
            + [joint.get_tc_component("RotatorComponent") for joint in arms],
        )
        if self._camera is not None and self._camera.valid():
            self._camera_offset = self._camera.transform.global_position - self._body.transform.global_position

    def ground_height(self, x: float, y: float) -> float:
        if self._terrain_world is None:
            return course_height(x, y)
        ray = Ray3(Vec3(x, y, 5.), Vec3(0., 0., -1.))
        for hit in self._terrain_world.raycast(ray):
            if hit.collider in self._terrain_colliders and hit.normal.z > .5:
                return hit.point.z
        return 0.

    def _find_climb_surfaces(self):
        from termin.colliders.collider_component import ColliderComponent
        from termin.collision import CollisionWorld

        scene = self.entity.scene
        self._collision_world = self._terrain_world or CollisionWorld.from_scene(scene)
        self._climb_colliders = {}
        # A box attached to a robot or a rotating mechanism is not scenery.
        for entity in scene.get_all_entities():
            surface = entity.get_component(ColliderComponent)
            if surface is None or surface.collider_type != "Box":
                continue
            if (surface.attached_collider not in self._terrain_colliders
                    and not any(parent.has_component_type("SpiderBuilderComponent")
                                or parent.has_tc_component("RotatorComponent") for parent in entity.ancestors())):
                self._climb_colliders[surface.attached_collider] = entity

    def _surface(self, index, x, y):
        retained = self._foot_supports[index]
        if not self._climb_step and retained is None:
            return self.ground_height(x, y), None
        floor = course_height(x, y) if self._terrain_world is None else 0.
        ray = Ray3(Vec3(x, y, 5.), Vec3(0., 0., -1.))
        for hit in self._collision_world.raycast(ray):
            if hit.normal.z <= .5:
                continue
            if hit.collider in self._terrain_colliders:
                return hit.point.z, None
            if hit.collider == retained or (self._climb_step and hit.collider in self._climb_colliders):
                if self._terrain_world is not None or hit.point.z >= floor:
                    return hit.point.z, hit.collider
        return floor, None

    def _read_angles(self) -> np.ndarray:
        return np.radians([[joint.require_field("coordinate")[0] for joint in leg]
                           for leg in self._rotators])

    def _apply_angles(self, angles: np.ndarray) -> None:
        for servos, targets in zip(self._servos, np.degrees(angles)):
            for servo, target in zip(servos, targets):
                servo.set_field("target_coordinate", float(target))

    def _limit_heading(self, target: float) -> float:
        offset = wrap(target - self._forward_heading)
        return wrap(self._forward_heading + max(-MAX_HEADING_LEAD, min(MAX_HEADING_LEAD, offset)))

    def on_mouse_button(self, event) -> None:
        if self._camera_offset is not None and event.button == MouseButton.RIGHT.value:
            self._orbit_drag = event.action == Action.PRESS.value
            event.handled = True

    def on_mouse_move(self, event) -> None:
        if not self._orbit_drag:
            return

        offset = self._camera_offset
        azimuth = math.atan2(offset.y, offset.x)
        pitch = math.atan2(offset.z, math.hypot(offset.x, offset.y))
        new_pitch = max(math.radians(12.), min(math.radians(80.), pitch + event.dy * CAMERA_DRAG_ANGLE))
        pitch_axis = Vec3(math.sin(azimuth), -math.cos(azimuth), 0.)
        orbit = (Quat.from_axis_angle(Vec3.unit_z(), -event.dx * CAMERA_DRAG_ANGLE)
                 * Quat.from_axis_angle(pitch_axis, new_pitch - pitch))
        # Rotate the authored view and its offset together to preserve the framing.
        self._camera_offset = orbit.rotate(offset)
        transform = self._camera.transform
        transform.set_global_orientation(orbit * transform.global_rotation)
        transform.set_global_position(self._body.transform.global_position + self._camera_offset)
        event.handled = True

    def on_key(self, event) -> None:
        if self.computer_controlled or self.race_finished:
            return
        if event.key == Key.C.value:
            if event.action == Action.PRESS.value:
                self._climb_held = True
            elif event.action == Action.RELEASE.value:
                self._climb_held = False
            event.handled = True
            return
        pace_key = event.key in (Key.W.value, Key.S.value)
        turn_key = event.key in (Key.A.value, Key.D.value)
        if self.status == "Physics unavailable" or (
                event.action != Action.PRESS.value
                and not ((pace_key or turn_key) and event.action == Action.REPEAT.value)):
            return
        if event.key == Key.R.value:
            if self.status == "Down" or self.status in GAIT_STALLED:
                self._recovery_requested = True
        elif self.status in ("Delivered", "Down", "Getting up", *GAIT_STALLED):
            return
        elif pace_key:
            increment = SPEED_INCREMENT if event.key == Key.W.value else -SPEED_INCREMENT
            self.speed = min(self.speed_limit, max(0., round(self.speed + increment, 2)))
        elif turn_key:
            angle = TURN_TAP
            if event.action == Action.REPEAT.value:
                # The OS may pause before the first repeat or send several repeats in a frame.
                interval = min(.1, self.elapsed - self._last_turn_time)
                angle = TARGET_TURN_RATE * interval
            self._last_turn_time = self.elapsed
            self.heading = self._limit_heading(self.heading + (angle if event.key == Key.A.value else -angle))
        elif event.key == Key.SPACE.value:
            self._climb_held = False
            self.speed = 0.
            self.heading = self._limit_heading(getattr(self, "_yaw", self._forward_heading))
        else:
            return
        event.handled = True

    def fixed_update(self, dt: float) -> None:
        if self.status == "Physics unavailable":
            return
        self._clock += dt
        if self._clock < .008:
            return
        dt, self._clock = self._clock, 0.
        if self._world is None or not self._world.telemetry.initialized:
            self.status = "Physics unavailable"
            if self._heading_marker is not None:
                self._heading_marker.set_visible(False)
            log.error("Cargo run stopped: the scene physics world is not running. "
                      "Check the selected physics backend and its SDK libraries.")
            return
        self.elapsed += dt
        body = np.asarray(self._body.model_matrix()).reshape(4, 4)
        self._forward_heading = math.atan2(-body[0, 1], body[1, 1])
        xy, z = body[:2, 3], body[2, 3]
        ground = self.ground_height(*xy)
        if self._anchored and (self._climb_step or any(self._foot_supports)):
            # An edge under the belly can be well above the legs that still
            # bear the load. Compare the body with its stance on that edge.
            ground = np.median(self._anchors[:, 2]) - self._tip_radius
        height = z - ground
        fallen = body[2, 2] < .53 or (self._anchored and height < .8)
        if self.status not in ("Down", "Getting up") and fallen:
            self.status = "Down"
            self.speed = 0.
            self._anchored = False
            self._recovery.release_legs()
            log.warning("Cargo spider fell at %.2f s", self.elapsed)
        if self._recovery_requested:
            self._recovery_requested = False
            self.speed = 0.
            self._anchored = False
            self._recovery.start(body)
            self.status = "Getting up"
        if self.status == "Getting up":
            self._update_recovery(dt, body, height)
        elif self.status != "Down" and self.status not in GAIT_STALLED:
            self.heading = self._limit_heading(self.heading)
            if self._anchored:
                self._advance(dt, body)
            elif self.elapsed >= 1.:
                self._capture(body)
        self._show_target(body)
        if self._camera_offset is not None:
            self._camera.transform.set_global_position(self._body.transform.global_position + self._camera_offset)
        if self._dock is None:
            return
        dock_offset = abs(xy - self._dock)
        if self.status == "Parked" and dock_offset[0] < 1.5 and dock_offset[1] < 1.4 and height > 1.1:
            self._dock_hold += dt
            if self._dock_hold >= 1.:
                self.status = "Delivered"
                log.info("Cargo delivered after %.2f s", self.elapsed)
        else:
            self._dock_hold = 0.

    def _show_target(self, body: np.ndarray) -> None:
        marker = self._heading_marker
        if marker is None:
            return
        visible = self.status in ("Settling", "Parked", "Walking")
        if marker.visible != visible:
            marker.set_visible(visible)
        if visible:
            xy = self._base_goal if self._anchored else body[:2, 3]
            marker.transform.set_global_position(Vec3(*xy, body[2, 3] + .70))
            marker.transform.set_global_orientation(Pose3.rotateZ(self.heading).ang)

    def _capture(self, body: np.ndarray, recovered: bool = False) -> None:
        self._kinematics = SpiderLegKinematics(self._body, robot_parts(self.entity))
        self._anchors = np.stack([position(foot) for foot in self._feet])
        self._base_goal = body[:2, 3].copy()
        self._yaw = math.atan2(body[1, 0], body[0, 0])
        if recovered:
            self.heading = self._forward_heading
        self._home_feet = (self._anchors[:, :2] - self._base_goal) @ body[:2, :2]
        if recovered:
            # Keep the actual contacts as anchors and restore the usual footprint
            # during the next transfers, starting with the most displaced foot.
            positions, _ = self._kinematics.evaluate(self._nominal)
            nominal_feet = positions[:, :2]
            offset = np.linalg.norm(self._home_feet - nominal_feet, axis=1)
            self._step_group = TRIPODS[np.argmax(offset)]
            self._home_feet = nominal_feet
        self._foot_supports = [None] * len(LEG_LABELS)
        self._support_local = np.zeros_like(self._anchors)
        self._climb_index = 0
        self._downhill = False
        self._height = 1.33
        self._angles = self._read_angles()
        self._swing_time = None
        self._ik_error_duration = 0.
        self._anchored = True
        self.status = "Parked"

    def _can_land(self, index: int, landing: np.ndarray, body: np.ndarray, velocity: np.ndarray) -> bool:
        future_body = body[:3, 3].copy()
        future_body[:2] += velocity * self._step_duration
        if self._climb_step:
            drop = self._swing_start[index, 2] - landing[2]
            if drop > .15:
                future_body[2] -= min(.23, .5 * drop)
        local = (landing - future_body) @ body[:3, :3]
        angles = self._angles[index:index + 1].copy()
        nominal = self._nominal[index:index + 1]
        legs = (index,)
        for _ in range(12):
            positions, jacobians = self._kinematics.evaluate(angles, legs)
            if np.linalg.norm(positions[0] - local) < .035:
                return True
            angles, _ = hierarchical_leg_step(
                angles, local[None, :], positions, jacobians, nominal, damping=.03, posture_gain=0., max_step=.18,
            )
            angles = np.clip(angles, self._limits[index, :, 0], self._limits[index, :, 1])
        positions, _ = self._kinematics.evaluate(angles, legs)
        return np.linalg.norm(positions[0] - local) < .035

    def _track_planted_supports(self):
        for i, support in enumerate(self._foot_supports):
            if support is None:
                continue
            pose = np.asarray(self._climb_colliders[support].model_matrix()).reshape(4, 4)
            anchored = pose[:3, :3] @ self._support_local[i] + pose[:3, 3]
            if np.linalg.norm(anchored - self._anchors[i]) > .003:
                self._anchors[i] = anchored

    def _plan_ledge_steps(self, body: np.ndarray) -> dict[int, LedgeStep]:
        rotation = rotation_xyz([0., 0., self._yaw])[:2, :2]
        velocity = rotation @ [0., -self._step_speed]
        lead = (1. + self._stance_lead) * self._step_duration
        landing = self._base_goal + velocity * lead + self._step_home @ rotation.T
        # Preview the surface in front of each foot so the trunk can pitch
        # before the first elevated foothold carries weight.
        self._preview_ground = np.array([self._surface(i, *xy)[0] for i, xy in enumerate(landing)])
        steps = {}
        for index in np.flatnonzero(self._swing_mask):
            try:
                step = plan_ledge_step(
                    self._swing_start[index], landing[index], self._tip_radius, LIFT,
                    lambda x, y: self._surface(index, x, y)[0],
                    lambda point: self._can_land(index, point, body, velocity), climbing=self._climb_step,
                )
            except NoReachableLanding as error:
                raise NoReachableLanding(f"{LEG_LABELS[index]}: {error}") from error
            if step is not None:
                steps[index] = step
        return steps

    def _configure_transfer(self):
        self._swing_time = 0.
        self._swing_start = self._anchors.copy()
        self._climb_step = self._climb_held
        self._step_home = self._home_feet
        self._step_speed = self.speed
        if self._climb_step:
            if self._climb_colliders is None:
                self._find_climb_surfaces()
            forward = np.array([math.sin(self._yaw), -math.cos(self._yaw)])
            # Broaden the stance as the leading feet approach a drop. The
            # trailing pair keeps this posture until it clears the edge.
            for i in (0, 1):
                probe = self._anchors[i, :2] + .55 * forward
                if self._anchors[i, 2] - self._tip_radius - self._surface(i, *probe)[0] > .18:
                    self._downhill = True
            if self._downhill:
                self._step_home = self._home_feet.copy()
                self._step_home[:, 0] += .12 * np.sign(self._home_feet[:, 0])
            self._step_speed = min(self.speed or CLIMB_PACE, CLIMB_PACE, self.speed_limit)
            self._step_duration = CLIMB_STEP_DURATION
            self._swing_mask = np.arange(len(LEG_LABELS)) == CLIMB_ORDER[self._climb_index]
            self._stance_lead = 2.5
        else:
            self._downhill = False
            self._step_duration = np.interp(self.speed, (NORMAL_PACE, FAST_PACE, MAX_SPEED, SPRINT_PACE),
                                            (NORMAL_STEP_DURATION, FAST_STEP_DURATION, FAST_STEP_DURATION, .32))
            self._swing_mask = TRIPODS == self._step_group
            self._stance_lead = .5

    def _advance(self, dt: float, body: np.ndarray) -> None:
        if self.status == "Delivered":
            return
        moving = abs(wrap(self.heading - self._yaw)) > .01 or self.speed > 0. or self._climb_held
        if any(self._foot_supports):
            self._track_planted_supports()
        if self._swing_time is None and not moving:
            self.status = "Parked"
            return
        if self._swing_time is None:
            self._configure_transfer()
            self._sampled_terrain = self._terrain_world is not None or self._climb_step or any(self._foot_supports)
            try:
                self._ledge_steps = self._plan_ledge_steps(body) if self._sampled_terrain else {}
            except NoReachableLanding as error:
                self.speed = 0.
                self.heading = self._yaw
                self.status = "IK stalled"
                log.error("Cargo gait stopped: %s", error)
                return
            if self._ledge_steps:
                # Allow time for vertical travel without increasing horizontal stride.
                scale = 3.8 if self._climb_step else LEDGE_DURATION_SCALE
                self._step_duration *= scale
                self._step_speed /= scale
        self.status = "Walking"
        turn = np.clip(wrap(self.heading - self._yaw), -GAIT_TURN_RATE*dt, GAIT_TURN_RATE*dt)
        self._yaw = wrap(self._yaw + turn)
        rotation = rotation_xyz([0., 0., self._yaw])
        # Finish a transfer on the yard at its planned pace when braking.
        step_speed = self._step_speed if self._sampled_terrain else self.speed
        velocity = rotation[:2, :2] @ [0., -step_speed]
        if not self._ledge_steps or self._swing_time < self._step_duration:
            self._base_goal += velocity * dt
        # Keep the trunk target within kinematic reach after a disturbed step.
        offset = self._base_goal - body[:2, 3]
        if np.linalg.norm(offset) > .14:
            self._base_goal = body[:2, 3] + offset * (.14/np.linalg.norm(offset))

        self._swing_time += dt
        mask = self._swing_mask
        progress = min(1., self._swing_time / self._step_duration)
        transfer = np.clip((progress - LIFT_END) / (TRANSFER_END - LIFT_END), 0., 1.)
        blend = transfer**2 * (3 - 2*transfer)
        clearance = LIFT * min(1., progress/.22, (1-progress)/.23)
        preload_depth = .03 * np.clip((progress - .78)/.22, 0., 1.)
        stride_lead = self._stance_lead * self._step_duration
        ideal = self._base_goal + velocity * stride_lead + self._step_home @ rotation[:2, :2].T
        targets = self._anchors.copy()
        targets[mask, :2] = (1-blend)*self._swing_start[mask, :2] + blend*ideal[mask]
        ground = np.array([self._surface(i, *xy)[0] for i, xy in enumerate(targets[:, :2])])
        targets[mask, 2] = ground[mask] + self._tip_radius + clearance - preload_depth
        for index, step in self._ledge_steps.items():
            targets[index] = step.target(self._swing_start[index], progress, blend, preload_depth)
            ground[index] = step.trunk_level(progress, blend, LIFT)
        if not self._sampled_terrain:
            level = min(ground)
        else:
            # Fit the nearby surface in heading coordinates. On a slope, a
            # level trunk would leave the uphill legs folded and the downhill
            # legs stretched even before the next transfer.
            offsets = (targets[:, :2] - self._base_goal) @ rotation[:2, :2]
            plane = np.column_stack((offsets, np.ones(len(offsets))))
            rise_ahead = self._preview_ground - ground
            support = ground
            if np.max(np.abs(rise_ahead)) > .17:
                support = ground + .6 * np.maximum(rise_ahead, 0.)
                if self._climb_step and self._downhill:
                    support += .05 * np.minimum(rise_ahead, 0.)
            grade_x, grade_y, level = np.linalg.lstsq(plane, support, rcond=None)[0]
            roll, pitch = np.clip(np.arctan([grade_y, -grade_x]), -.24, .24)
            if self._climb_step:
                descent = np.max(self._anchors[:, 2] - self._tip_radius - self._preview_ground)
                if descent > .15:
                    level -= min(.04, .20 * descent)
            rotation = rotation_xyz([roll, pitch, self._yaw])
        if self._climb_step:
            # At the knee stop, a raised foot must swing outboard to clear
            # the lip. Bring it back over the selected foothold on descent.
            bow = min(1., progress / LIFT_END, (1. - progress) / (1. - TRANSFER_END))
            excess = np.maximum(0., targets[mask, 2] - level - .12)
            outboard = np.array([math.cos(self._yaw), math.sin(self._yaw)])
            targets[mask, :2] += (bow * excess * np.sign(self._home_feet[mask, 0]))[:, None] * outboard
        desired = np.array([*self._base_goal, self._height + level])
        if self._climb_step and progress >= 1. and self._ledge_steps:
            index, step = next(iter(self._ledge_steps.items()))
            if step.start_ground - step.landing_ground > .15:
                # The sole can still hang above the floor at full extension.
                # Transfer weight toward it gradually while the other feet hold.
                load = min(1., (self._swing_time - self._step_duration) / .55)
                toward = targets[index, :2] - self._base_goal
                toward /= max(np.linalg.norm(toward), .01)
                desired[:2] += .10 * load * toward
                desired[2] -= .10 * load
        local = (targets - desired) @ rotation
        # A swinging foot tracks the world target from the measured trunk pose.
        local[mask] = (targets[mask] - body[:3, 3]) @ body[:3, :3]
        self._angles, residual = self._kinematics.step(
            self._angles, local, self._nominal, damping=.03,
            posture_gain=.05, max_step=.045,
        )
        self._angles = np.clip(self._angles, self._limits[:, :, 0], self._limits[:, :, 1])
        self._apply_angles(self._angles)
        self._ik_error_duration = self._ik_error_duration + dt if residual > .20 else 0.
        if self._ik_error_duration > .30:
            self.speed = 0.
            self.status = "IK stalled"
            log.error("Cargo gait stopped: IK residual %.3f m", residual)
        elif progress >= 1.:
            feet = np.stack([position(foot) for foot in self._feet])
            surfaces = [self._surface(i, *foot[:2]) for i, foot in enumerate(feet)]
            support_heights = np.array([z for z, _ in surfaces])
            contact = feet[:, 2] - self._tip_radius - support_heights
            landed = np.abs(contact) <= .035 if self._climb_step else contact <= .035
            for index, step in self._ledge_steps.items():
                landed[index] = (abs(contact[index]) <= .035
                                 and abs(support_heights[index] - step.landing_ground) <= .035)
            if np.all(landed[mask]):
                for i in np.flatnonzero(mask):
                    support = surfaces[i][1]
                    self._foot_supports[i] = support
                    if support is not None:
                        pose = np.asarray(self._climb_colliders[support].model_matrix()).reshape(4, 4)
                        self._support_local[i] = np.linalg.solve(pose[:3, :3], feet[i] - pose[:3, 3])
                self._anchors[mask] = feet[mask]
                if self._climb_step:
                    if (self._downhill and CLIMB_ORDER[self._climb_index] in (4, 5)
                            and any(s.start_ground - s.landing_ground > .18 for s in self._ledge_steps.values())
                            and np.ptp(self._anchors[:, 2]) < .10):
                        self._downhill = False
                    self._step_group = 1 - TRIPODS[CLIMB_ORDER[self._climb_index]]
                    self._climb_index = (self._climb_index + 1) % len(CLIMB_ORDER)
                else:
                    self._step_group = 1 - self._step_group
                self._swing_time = None
                if not moving:
                    self.status = "Parked"
            elif self._swing_time > self._step_duration + .7:
                self.speed = 0.
                self.heading = self._yaw
                self.status = "Touchdown stalled"
                log.error("Cargo gait stopped: expected ground under %s, foot positions %s",
                          targets[mask].round(3), feet[mask].round(3))

    def _update_recovery(self, dt: float, body: np.ndarray, height: float) -> None:
        supported = False
        if body[2, 2] > .94 and height > 1.20 and self._world.telemetry.active_contact_count >= 3:
            feet = [position(foot) for foot in self._feet]
            supported = sum(abs(z - self._tip_radius - self.ground_height(x, y)) < .035
                            for x, y, z in feet) >= 5
        outcome = self._recovery.update(dt, body, supported)
        if outcome == "standing":
            self._capture(body, recovered=True)
            log.info("Cargo spider regained its stance")
        elif outcome == "failed":
            self.status = "Down"
            self._recovery.release_legs()
            log.warning("Cargo spider could not regain its stance (up %.2f, height %.2f m)",
                        body[2, 2], height)
