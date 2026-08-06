from __future__ import annotations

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

LegGeometry = spider_ik_math.LegGeometry
hierarchical_leg_step = spider_ik_math.hierarchical_leg_step
leg_forward = spider_ik_math.leg_forward
rotation_xyz = spider_ik_math.rotation_xyz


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
                self.geometries,
                self.coordinates,
                damping=0.01,
                posture_gain=0.05,
                max_step=math.radians(5.0),
            )
        self.assertLess(error, 1.0e-4)


if __name__ == "__main__":
    unittest.main()
