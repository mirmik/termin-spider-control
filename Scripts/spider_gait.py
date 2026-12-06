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
LEDGE_LOOKAHEAD = .35
LIP_CLEARANCE = .065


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

    def trunk_level(self, progress: float, blend: float, high_step: float) -> float:
        rise = self.landing_ground - self.start_ground
        if rise > high_step:
            blend = min(1., progress / LIFT_END)
        elif rise < -high_step:
            blend = max(0., (progress - TRANSFER_END) / (1. - TRANSFER_END))
        return self.start_ground + blend * rise


def plan_ledge_step(
    start: np.ndarray,
    ideal: np.ndarray,
    tip_radius: float,
    lift: float,
    ground_height: Callable[[float, float], float],
    can_land: Callable[[np.ndarray], bool],
    *, climbing: bool = False,
) -> LedgeStep | None:
    """Return a fixed trajectory for a ledge, or keep the normal gait on a continuous surface."""
    travel = ideal - start[:2]
    distance = np.linalg.norm(travel)
    if distance < 1.e-6:
        return None
    direction = travel / distance
    margin = tip_radius + TERRAIN_SAMPLE_SPACING
    horizon = distance + max(LEDGE_LOOKAHEAD, 2. * margin)
    samples = np.linspace(0., horizon, math.ceil(horizon / TERRAIN_SAMPLE_SPACING) + 1)
    heights = np.array([ground_height(*(start[:2] + direction * offset)) for offset in samples])
    jumps = np.abs(np.diff(heights))
    ledges = np.flatnonzero(jumps > LEDGE_HEIGHT)
    clearance = margin + (.25 if climbing else .5) * jumps
    ledges = ledges[samples[ledges] <= distance + clearance[ledges]]
    if not ledges.size:
        return None

    # Keep the angled shin, as well as the tip, away from the riser. Try the
    # desired stride, then the closest safe far-side and near-side footholds.
    far = samples[ledges[-1] + 1] + clearance[ledges[-1]]
    near = samples[ledges[0]] - clearance[ledges[0]]
    lateral = np.array([-direction[1], direction[0]])
    offsets = [max(distance, far), far]
    if climbing:
        offsets.extend((far + .12, far + .24))
    offsets.append(near)
    spreads = (0., .12, -.12, .24, -.24)
    if climbing:
        spreads += (.38, -.38, .52, -.52)
    for offset in dict.fromkeys(offsets):
        if offset < margin:
            continue
        center = start[:2] + direction * offset
        center_level = ground_height(*center)
        for spread in spreads:
            xy = center + spread * lateral
            level = ground_height(*xy) if spread else center_level
            if abs(level - center_level) > LEDGE_HEIGHT:
                continue
            rim = (xy + tip_radius * axis for axis in (direction, -direction, lateral, -lateral))
            if any(abs(ground_height(*point) - level) > LEDGE_HEIGHT for point in rim):
                continue
            landing = np.array([*xy, level + tip_radius])
            if not can_land(landing):
                continue
            top = max(level, np.max(heights[samples <= offset]))
            if spread or offset > horizon:
                intervals = math.ceil(np.linalg.norm(xy - start[:2]) / TERRAIN_SAMPLE_SPACING)
                path = np.linspace(start[:2], xy, intervals + 1)
                top = max(ground_height(*point) for point in path)
            apex = max(start[2], top + tip_radius) + min(lift, LIP_CLEARANCE)
            return LedgeStep(landing, heights[0], level, apex)

    if climbing:
        # A previous long step can put the foot ahead of its next nominal
        # footprint. Keep its usable perch until the trunk catches up.
        level = ground_height(*start[:2])
        landing = np.array([*start[:2], level + tip_radius])
        if abs(start[2] - landing[2]) < .045 and can_land(landing):
            return LedgeStep(landing, level, level, landing[2] + LIP_CLEARANCE)
    raise NoReachableLanding(f"no safe reachable landing past {start[:2].round(3)} toward {ideal.round(3)}")
