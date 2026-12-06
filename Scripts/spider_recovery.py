"""Servo trajectories for reorienting the free cargo spider on the ground."""

from collections import deque

import numpy as np


# Rows follow LEG_LABELS (yaw, hip, knee), then the two arms (shoulder, elbow).
# Angles are degrees. Each phase specifies travel and hold time in seconds.
# The first pose braces the limbs before the push, so the roll can start
# from different passive leg configurations after impact.
RIGHT_ROLL = (
    ((
        (65., -10., -63.), (-65., -34., 55.),
        (0., -35., -47.), (0., 10., 7.),
        (-65., -10., -63.), (65., -34., 55.),
        (-58., 72.), (-58., 72.),
    ), .55, .4),
    ((
        (-20.24, 51.56, 0.0), (16.2, -79.52, 0.0),
        (-15.84, 59.69, -68.27), (34.95, -85.0, 0.0),
        (14.06, 62.03, -59.03), (-53.52, -7.0, 0.0),
        (63.25, -0.97), (67.05, -81.0),
    ), 0.2026, 0.15),
    ((
        (-3.71, -85.0, -26.74), (-1.98, 61.61, 65.02),
        (-5.7, -32.71, -50.01), (44.83, 48.32, 59.18),
        (42.3, -77.36, -44.15), (36.03, 77.8, 85.0),
        (-85.0, 44.37), (37.68, -85.0),
    ), 0.3539, 0.2),
    ((
        (-65.0, -39.18, -57.5), (-4.71, 55.39, 0.0),
        (-6.75, 35.61, -85.0), (4.16, 83.33, 0.0),
        (32.21, -78.8, -36.11), (-29.91, 13.99, 33.54),
        (-49.73, 48.72), (33.71, -85.0),
    ), 0.5973, 0.2),
)
RIGHT_RISE = (2., .8)

BACK_ROLL = (
    ((
        (40., 85., -7.), (-40., -85., 7.),
        (0., 85., -7.), (0., -85., 7.),
        (-40., 85., -7.), (40., -85., 7.),
        (-58., 72.), (-58., 72.),
    ), .48, .50),
    ((
        (57.09, -49.06, -17.83), (47.45, -41.73, 17.65),
        (-5.03, -46.1, -81.36), (30.8, -2.73, 56.29),
        (-1.09, -65.03, -48.84), (-48.95, -26.61, 83.0),
        (17.2, 23.42), (7.59, 33.95),
    ), 0.1712, 0.15),
    ((
        (-29.67, -32.72, -74.28), (-18.53, 68.98, 67.26),
        (-6.57, -66.4, -3.44), (-62.13, -4.05, 76.98),
        (64.34, -2.35, -57.22), (65.0, -18.73, 30.88),
        (43.67, -55.18), (-30.45, -47.62),
    ), 0.4363, 0.2),
    ((
        (-52.82, 10.1, -82.46), (-20.76, 30.09, 3.2),
        (-8.3, 77.48, -62.56), (16.6, 36.39, 85.0),
        (52.59, -73.53, -63.4), (-17.44, 53.47, 66.39),
        (70.57, 27.8), (-4.76, -35.91),
    ), 0.8722, 0.2),
)
BACK_RISE = (1.67, .53)


def servo_targets(pose, mirror):
    legs = np.array(pose[:6]).reshape(3, 2, 3)
    arms = np.array(pose[6:])
    if mirror:
        # Reflection reverses leg joint axes in Y/Z but preserves arm axes in X.
        legs = -legs[:, ::-1]
        arms = arms[::-1]
    return np.concatenate((legs.ravel(), arms.ravel()))


class SpiderRecovery:
    """Brace, roll towards the feet and extend into the authored stance."""

    def __init__(self, servos, rotators):
        self._servos = servos
        self._rotators = rotators
        self._nominal = np.array([servo.require_field("target_coordinate") for servo in servos])
        self._standing_gains = [(servo.require_field("position_gain"), servo.require_field("velocity_gain"))
                                for servo in servos]

    def release_legs(self):
        for servo in self._servos[:18]:
            servo.set_field("position_control_enabled", False)
            servo.set_field("velocity_gain", 4.)

    def start(self, body):
        for servo in self._servos:
            servo.set_field("position_control_enabled", True)
            servo.set_field("position_gain", 200.)
            servo.set_field("velocity_gain", 15.)
        from_back = body[2, 2] < -.5
        poses = BACK_ROLL if from_back else RIGHT_ROLL
        self._rise_duration, self._roll_threshold = BACK_RISE if from_back else RIGHT_RISE
        mirror = body[2, 0] < -.05 if from_back else body[2, 0] > 0.
        if body[2, 2] >= .65:
            poses = ()  # Already belly-down. Extend directly into the stance.
        self._phases = deque((servo_targets(pose, mirror), duration, hold)
                             for pose, duration, hold in poses)
        self._elapsed = 0.
        self._steady = 0.
        self._target = None
        self._rising = False

    def update(self, dt, body, supported):
        if self._rising:
            self._steady = self._steady + dt if supported else 0.
            if self._steady >= .3 and self._elapsed >= self._duration:
                for servo, (kp, kd) in zip(self._servos, self._standing_gains):
                    servo.set_field("position_gain", kp)
                    servo.set_field("velocity_gain", kd)
                return "standing"
            if self._elapsed >= self._duration + 1.8:
                return "failed"
        else:
            if body[2, 2] > self._roll_threshold:
                self._phases.clear()
                self._target = None
            if self._target is None or self._elapsed + .5 * dt >= self._duration + self._hold:
                if self._phases:
                    self._target, self._duration, self._hold = self._phases.popleft()
                else:
                    self._target, self._duration, self._hold = self._nominal, self._rise_duration, 0.
                    self._rising = True
                self._origin = np.array([joint.require_field("coordinate")[0] for joint in self._rotators])
                self._elapsed = 0.

        self._elapsed += dt
        u = min(self._elapsed / self._duration, 1.)
        targets = self._origin + u*u*(3. - 2.*u) * (self._target - self._origin)
        for servo, target in zip(self._servos, targets):
            servo.set_field("target_coordinate", float(target))
        return "moving"
