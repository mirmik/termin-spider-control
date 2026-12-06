import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np


spec = importlib.util.spec_from_file_location(
    "spider_gait", Path(__file__).resolve().parents[1] / "Scripts" / "spider_gait.py",
)
assert spec is not None and spec.loader is not None
spider_gait = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = spider_gait
spec.loader.exec_module(spider_gait)

TIP_RADIUS = .025
STEP_HEIGHT = .16
EDGE = .20


class SpiderGaitTest(unittest.TestCase):
    def test_climbs_before_horizontal_transfer_and_lowers_after_it(self):
        for ascent in (True, False):
            with self.subTest(ascent=ascent):
                def ground(x, _y):
                    return STEP_HEIGHT if (x >= EDGE) == ascent else 0.

                start = np.array([0., 0., ground(0., 0.) + TIP_RADIUS])
                step = spider_gait.plan_ledge_step(
                    start, np.array([EDGE, 0.]), TIP_RADIUS, .15, ground, lambda _: True,
                )
                self.assertIsNotNone(step)
                np.testing.assert_allclose(step.target(start, 0., 0., 0.), start)
                above_start = step.target(start, spider_gait.LIFT_END, 0., 0.)
                above_landing = step.target(start, spider_gait.TRANSFER_END, 1., 0.)
                self.assertEqual(above_start[0], start[0])
                self.assertGreaterEqual(above_landing[0] - EDGE, TIP_RADIUS)
                self.assertGreater(above_start[2], STEP_HEIGHT + TIP_RADIUS)
                self.assertAlmostEqual(above_start[2], above_landing[2])
                touchdown = step.target(start, 1., 1., 0.)
                self.assertAlmostEqual(touchdown[2], ground(*touchdown[:2]) + TIP_RADIUS)

    def test_high_ledge_uses_reachable_side_foothold_and_clears_its_path(self):
        def ground(x, y):
            if .08 < x < .16 and abs(y) > .025:
                return .40
            return .30 if x >= EDGE else 0.

        step = spider_gait.plan_ledge_step(
            np.array([0., 0., TIP_RADIUS]), np.array([.45, 0.]), TIP_RADIUS, .15,
            ground, lambda foot: foot[1] > .1,
        )
        self.assertGreater(step.landing[1], .1)
        self.assertGreater(step.apex - TIP_RADIUS, .40)
        self.assertAlmostEqual(step.landing[2], .30 + TIP_RADIUS)
        self.assertAlmostEqual(step.trunk_level(spider_gait.LIFT_END, 0., .15), .30)

    def test_trunk_stays_above_a_high_ledge_until_lowering(self):
        step = spider_gait.LedgeStep(np.array([.4, 0., TIP_RADIUS]), .30, 0., .39)
        self.assertAlmostEqual(step.trunk_level(spider_gait.TRANSFER_END, 1., .15), .30)
        self.assertAlmostEqual(step.trunk_level(1., 1., .15), 0.)

    def test_shortens_step_when_only_near_side_is_reachable(self):
        def ground(x, _y):
            return STEP_HEIGHT if x >= EDGE else 0.

        start = np.array([0., 0., TIP_RADIUS])
        step = spider_gait.plan_ledge_step(
            start, np.array([.30, 0.]), TIP_RADIUS, .15, ground, lambda foot: foot[2] <= TIP_RADIUS,
        )
        self.assertIsNotNone(step)
        self.assertGreaterEqual(EDGE - step.landing[0], TIP_RADIUS)
        with self.assertRaises(spider_gait.NoReachableLanding):
            spider_gait.plan_ledge_step(
                start, np.array([.30, 0.]), TIP_RADIUS, .15, ground, lambda _: False,
            )

    def test_keeps_the_regular_gait_on_a_ramp(self):
        self.assertIsNone(spider_gait.plan_ledge_step(
            np.array([0., 0., TIP_RADIUS]), np.array([.5, 0.]), TIP_RADIUS, .15,
            lambda x, _y: .25 * x, lambda _: True,
        ))
