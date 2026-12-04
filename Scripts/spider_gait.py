"""Plan swing-foot clearance across discontinuities in the walkable surface."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math

import numpy as np


LIFT_END = .22
TRANSFER_END = .77
TERRAIN_SAMPLE_SPACING = .02
LEDGE_HEIGHT = .075


class NoReachableLanding(ValueError):
    """The foot cannot cross the ledge or land safely on the approach side."""


@dataclass(frozen=True)
class LedgeStep:
    landing: np.ndarray
    start_ground: float
    landing_ground: float
    apex: float

    def target(self, start: np.ndarray, progress: float, blend: float, preload: float) -> np.ndarray:
        xy = start[:2] + blend * (self.landing[:2] - start[:2])
        rise = min(1., progress / LIFT_END)
        lower = max(0., (progress - TRANSFER_END) / (1. - TRANSFER_END))
        rise = rise**2 * (3. - 2. * rise)
        lower = lower**2 * (3. - 2. * lower)
        z = start[2] + rise * (self.apex - start[2]) + lower * (self.landing[2] - self.apex)
        return np.array([*xy, z - preload])


def plan_ledge_step(
    start: np.ndarray,
    ideal: np.ndarray,
    tip_radius: float,
    lift: float,
    ground_height: Callable[[float, float], float],
    can_land: Callable[[np.ndarray], bool],
) -> LedgeStep | None:
    """Return a fixed trajectory for a ledge, or keep the normal gait on a continuous surface."""
    travel = ideal - start[:2]
    distance = np.linalg.norm(travel)
    if distance < 1.e-6:
        return None
    direction = travel / distance
    margin = tip_radius + TERRAIN_SAMPLE_SPACING
    horizon = distance + 2. * margin
    samples = np.linspace(0., horizon, math.ceil(horizon / TERRAIN_SAMPLE_SPACING) + 1)
    heights = np.array([ground_height(*(start[:2] + direction * offset)) for offset in samples])
    ledges = np.flatnonzero(np.abs(np.diff(heights)) > LEDGE_HEIGHT)
    ledges = ledges[samples[ledges] <= distance + margin]
    if not ledges.size:
        return None

    # Leave room for the contact sphere on the far side of the lip.
    # A shorter step on the near side is possible when the far landing is out of reach.
    far = max(distance, samples[ledges[-1] + 1] + margin)
    near = samples[ledges[0]] - margin
    lateral = np.array([-direction[1], direction[0]])
    for offset in (far, near):
        if offset < margin:
            continue
        xy = start[:2] + direction * offset
        level = ground_height(*xy)
        rim = (xy + tip_radius * axis for axis in (direction, -direction, lateral, -lateral))
        if any(abs(ground_height(*point) - level) > LEDGE_HEIGHT for point in rim):
            continue
        landing = np.array([*xy, level + tip_radius])
        if not can_land(landing):
            continue
        top = max(float(np.max(heights[samples <= offset])), level)
        apex = max(start[2] + lift, top + tip_radius + .06)
        return LedgeStep(landing, heights[0], level, apex)

    raise NoReachableLanding(f"no safe reachable landing past {start[:2].round(3)} toward {ideal.round(3)}")
