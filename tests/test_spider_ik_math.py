from __future__ import annotations

from dataclasses import dataclass
import math
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

MODULE_PATH = Path(__file__).resolve().parents[1] / "Scripts" / "spider_ik_math.py"
SPEC = importlib.util.spec_from_file_location("spider_ik_math", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
spider_ik_math = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = spider_ik_math
SPEC.loader.exec_module(spider_ik_math)

hierarchical_leg_step = spider_ik_math.hierarchical_leg_step
rotation_xyz = spider_ik_math.rotation_xyz


@dataclass(frozen=True)
class LegGeometry:
    attachment: np.ndarray
    side: float
    coxa_length: float
    femur_length: float
    tibia_length: float


def leg_forward(coordinates: np.ndarray, geometry: LegGeometry) -> np.ndarray:
    """Return the foot point in body coordinates for yaw/pitch/pitch angles."""
    yaw, hip, knee = (float(value) for value in coordinates)
    rz = rotation_xyz(np.array([0.0, 0.0, yaw]))
    ry_hip = rotation_xyz(np.array([0.0, hip, 0.0]))
    ry_lower = rotation_xyz(np.array([0.0, hip + knee, 0.0]))
    coxa = np.array([geometry.side * geometry.coxa_length, 0.0, 0.0])
    femur = np.array([0.0, 0.0, -geometry.femur_length])
    tibia = np.array([0.0, 0.0, -geometry.tibia_length])
    return geometry.attachment + rz @ (coxa + ry_hip @ femur + ry_lower @ tibia)


def leg_jacobian(coordinates: np.ndarray, geometry: LegGeometry) -> np.ndarray:
    """Numerical 3x3 Jacobian in metres per radian."""
    epsilon = 1.0e-6
    result = np.zeros((3, 3), dtype=float)
    for index in range(3):
        delta = np.zeros(3, dtype=float)
        delta[index] = epsilon
        result[:, index] = (
            leg_forward(coordinates + delta, geometry)
            - leg_forward(coordinates - delta, geometry)
        ) / (2.0 * epsilon)
    return result


class SpiderIkMathTest(unittest.TestCase):
    def setUp(self) -> None:
        body_length = 1.90
        body_width = 1.28
        hip_drop = 0.10
        specs = (
            (-body_width * 0.39, -body_length * 0.45, -1.0, 40.0),
            (body_width * 0.39, -body_length * 0.45, 1.0, -40.0),
            (-body_width * 0.485, 0.0, -1.0, 0.0),
            (body_width * 0.485, 0.0, 1.0, 0.0),
            (-body_width * 0.39, body_length * 0.45, -1.0, -40.0),
            (body_width * 0.39, body_length * 0.45, 1.0, 40.0),
        )
        self.geometries = tuple(
            LegGeometry(np.array([x, y, -hip_drop]), side, 0.28, 0.70, 0.82)
            for x, y, side, _ in specs
        )
        self.coordinates = np.radians(
            np.array([[yaw, -55.0 * side, 55.0 * side] for _, _, side, yaw in specs])
        )

    def test_bounded_step_uses_free_joint_at_a_stop(self):
        angles = np.zeros((1, 3))
        jacobian = np.array([[[1., 1., 0.], [0., 0., 0.], [0., 0., 1.]]])
        limits = np.array([[[-1., 0.], [-1., 1.], [-1., 1.]]])
        result = spider_ik_math.bounded_leg_step(
            angles, np.array([[.2, 0., 0.]]), np.zeros_like(angles), jacobian, angles, limits,
            max_step=.3, posture_gain=0.,
        )
        np.testing.assert_allclose(result[0], [0., .2, 0.], atol=.001)

    def test_initial_feet_are_symmetric(self) -> None:
        feet = np.asarray(
            [leg_forward(q, geometry) for q, geometry in zip(self.coordinates, self.geometries)]
        )
        np.testing.assert_allclose(feet[0], np.array([-feet[1, 0], feet[1, 1], feet[1, 2]]))
        np.testing.assert_allclose(feet[4], np.array([-feet[5, 0], feet[5, 1], feet[5, 2]]))

    def test_joint_solver_tracks_small_body_pose_change(self) -> None:
        anchors = np.asarray(
            [leg_forward(q, geometry) for q, geometry in zip(self.coordinates, self.geometries)]
        )
        desired_position = np.array([0.05, -0.04, 0.03])
        desired_rotation = rotation_xyz(np.radians(np.array([2.0, -2.0, 1.0])))
        targets = np.asarray(
            [desired_rotation.T @ (anchor - desired_position) for anchor in anchors]
        )
        coordinates = self.coordinates.copy()
        for _ in range(20):
            coordinates, error = hierarchical_leg_step(
                coordinates,
                targets,
                np.array([leg_forward(q, g) for q, g in zip(coordinates, self.geometries)]),
                np.array([leg_jacobian(q, g) for q, g in zip(coordinates, self.geometries)]),
                self.coordinates,
                damping=0.01,
                posture_gain=0.05,
                max_step=math.radians(5.0),
            )
        self.assertLess(error, 1.0e-4)

    @unittest.skipUnless(importlib.util.find_spec("termin"), "requires the Termin SDK player")
    def test_articulation_matches_numerical_stance_and_landing(self) -> None:
        from termin.player.headless import HeadlessRuntime

        runtime = HeadlessRuntime(MODULE_PATH.parents[1], "Scenes/SpiderRace.scene")
        try:
            runtime.initialize()
            for _ in range(75):
                runtime.step(1 / 60)
            for name in ("Spider Generator", "Computer Spider"):
                driver = runtime.scene.find_entity_by_name(name).get_python_component("SpiderCargoComponent")
                self.assertTrue(driver._anchored)
                self.check_articulation(driver)
                del driver
        finally:
            runtime.shutdown()

    @unittest.skipUnless(importlib.util.find_spec("termin"), "requires the Termin SDK player")
    def test_pose_controller_survives_startup_and_commands_stance(self) -> None:
        from termin.player.headless import HeadlessRuntime

        runtime = HeadlessRuntime(MODULE_PATH.parents[1], "Scenes/Main.scene")
        try:
            runtime.initialize()
            driver = runtime.scene.find_entity_by_name("Spider Generator").get_python_component("SpiderPoseIKComponent")
            # Exercise capture and a nonzero pose target regardless of demo settings.
            driver.settle_time = .5
            driver.demo_enabled = False
            for _ in range(90):
                runtime.step(1 / 60)
            self.assertTrue(driver._captured)
            from termin.geombase import Vec3
            driver.target_offset = Vec3(.015, 0., 0.)
            for _ in range(12):
                runtime.step(1 / 60)
            self.assertGreater(np.max(np.abs(driver._coordinates - driver._nominal_coordinates)), .001)
            self.assertTrue(np.isfinite(driver.last_foot_error))
            del driver
        finally:
            runtime.shutdown()

    def check_articulation(self, driver) -> None:
        kinematics = driver._kinematics
        model = kinematics.owner.articulation
        state = model.coordinates, model.velocities
        for angles in (self.coordinates, self.coordinates + [0.23, -0.13, 0.19]):
            positions, blocks = kinematics.evaluate(angles)
            expected = np.array([leg_forward(q, g) for q, g in zip(angles, self.geometries)])
            numeric = [leg_jacobian(q, g) for q, g in zip(angles, self.geometries)]
            np.testing.assert_allclose(positions, expected, atol=1e-8, rtol=0)
            np.testing.assert_allclose(blocks, numeric, atol=1e-8, rtol=0)
            # Original stacked 18-coordinate calculation, including the posture term.
            dense = np.zeros((18, 18))
            for i, block in enumerate(numeric):
                dense[3*i:3*i+3, 3*i:3*i+3] = block
            targets = expected + [0.018, -0.012, 0.015]
            pinv = dense.T @ np.linalg.solve(dense @ dense.T + .03**2 * np.eye(18), np.eye(18))
            posture = .05 * (self.coordinates - angles).ravel()
            step = pinv @ (targets - expected).ravel() + (np.eye(18) - pinv @ dense) @ posture
            updated, error = kinematics.step(angles, targets, self.coordinates, damping=.03,
                                             posture_gain=.05, max_step=.045)
            np.testing.assert_allclose(updated, angles + np.clip(step.reshape(6, 3), -.045, .045),
                                       atol=1e-8, rtol=0)
            self.assertAlmostEqual(error, .018)
            # A landing trial replaces only the candidate leg's command.
            for i in (0, 5):
                point, jacobian = kinematics.evaluate(angles[i:i+1], (i,))
                np.testing.assert_allclose(point[0], expected[i], atol=1e-8, rtol=0)
                np.testing.assert_allclose(jacobian[0], numeric[i], atol=1e-8, rtol=0)
        self.assertEqual((model.coordinates, model.velocities), state)


if __name__ == "__main__":
    unittest.main()
