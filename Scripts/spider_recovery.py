"""Servo trajectories for reorienting the free cargo spider on the ground."""

from collections import deque

import numpy as np


# Rows follow LEG_LABELS, then left and right arm. Leg values are yaw, hip,
# knee in degrees and arm values are shoulder, elbow. Both sets are expressed
# for the right side down, with timing tuned in the native cargo scene.
BRACE_RIGHT = (
    (-65., 28.36, 85.), (-65., 85., 14.53),
    (36.73, 28.83, 85.), (-65., 79.74, 1.99),
    (65., -28.36, 85.), (-65., 85., 14.53),
    (76.07, -2.52), (-22.48, 41.16),
)
ROLL_RIGHT = (
    (-65., 20.07, 78.20), (15.79, 85., 85.),
    (35.64, 19.29, 78.20), (15.79, 85., 83.22),
    (65., -20.07, 78.20), (15.79, 85., 85.),
    (-.13, 60.74), (51.63, 72.48),
)
BRACE_LEFT = (
    (-15.74, -51.136, 28.691), (-65., 85., 16.89),
    (61.78, 65., 6.664), (-65., 85., 2.36),
    (31.014, 37.09, 38.003), (-65., 85., -1.012),
    (74.227, -2.272), (-14.438, 74.36),
)
ROLL_LEFT = (
    (-8.026, 20.31, 28.88), (63.981, 69.91, 84.252),
    (44.94, 65., 36.679), (59.74, 58.15, 53.528),
    (5.441, -20.31, 28.88), (55.95, 69.17, 75.99),
    (33.07, 36.156), (12.875, 68.311),
)


# Loaded spider on its back. Three measured servo poses shift the support
# from the cargo box to the limbs before handing off to side recovery.
# Same row order and axes as the side poses above. Motion durations are
# aligned to the cargo controller's 8 ms update interval.
BACK_ROLL = (
    ((
        (-62.7431, 73.1067, -73.4212), (45.4605, 79.9447, -21.4776),
        (31.8025, 18.1411, 0.5097), (26.8543, 54.0868, 54.7789),
        (37.5998, 80.4973, -18.0926), (-53.1208, 51.1709, 81.8453),
        (18.3896, -19.876), (-4.7659, 2.2862),
    ), 0.144, 0.0),
    ((
        (65.0, -1.7124, -74.8891), (-58.9542, 33.5897, 67.1286),
        (-59.9989, -23.1251, 10.1277), (27.7611, 50.8258, 33.8196),
        (52.1433, -7.9155, -81.6059), (18.4462, 32.2007, 43.7321),
        (-11.5869, -7.7674), (-38.5511, -85.0),
    ), 0.44, 0.0),
    ((
        (59.1965, -33.9707, -67.2962), (-34.3709, 69.0926, 8.5183),
        (-2.9123, -84.7997, -64.922), (-33.967, -21.2067, 78.0729),
        (65.0, -75.3934, -78.8792), (-26.5204, -0.8155, -83.7771),
        (-34.9082, 45.476), (-24.2016, -15.7867),
    ), 0.928, 0.21),
)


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

    def release_legs(self):
        for servo in self._servos[:18]:
            servo.set_field("position_control_enabled", False)
            servo.set_field("velocity_gain", 4.)

    def start(self, body):
        for servo in self._servos:
            servo.set_field("position_control_enabled", True)
            servo.set_field("velocity_gain", 10.)
        self._rolling_from_back = body[2, 2] < -.85
        if self._rolling_from_back:
            mirror = body[2, 0] < -.05
            self._phases = deque((servo_targets(pose, mirror), duration, hold)
                                 for pose, duration, hold in BACK_ROLL)
        else:
            self._plan_side_roll(body)
        self._elapsed = 0.
        self._steady = 0.
        self._target = None
        self._rising = False

    def _plan_side_roll(self, body):
        left_down = body[2, 0] > 0.
        brace, roll = (BRACE_LEFT, ROLL_LEFT) if left_down else (BRACE_RIGHT, ROLL_RIGHT)
        self._roll_threshold = .559 if left_down else .515
        self._rise_duration = 1.9 if left_down else 1.613
        self._phases = deque()
        if body[2, 2] < .65:
            timings = ((.956, .129), (.859, .216)) if left_down else ((.982, .196), (.589, .084))
            for pose, (duration, hold) in zip((brace, roll), timings):
                self._phases.append((servo_targets(pose, left_down), duration, hold))

    def update(self, dt, body, supported):
        if (self._rolling_from_back and not self._phases and self._target is not None
                and self._elapsed + .5 * dt >= self._duration + self._hold):
            self._rolling_from_back = False
            if body[2, 2] < -.35:
                return "failed"
            self._plan_side_roll(body)
            self._target = None

        if self._rising:
            self._steady = self._steady + dt if supported else 0.
            if self._steady >= .3 and self._elapsed >= self._duration:
                return "standing"
            if self._elapsed >= self._duration + 1.8:
                return "failed"
        else:
            if not self._rolling_from_back and body[2, 2] > self._roll_threshold:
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
