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
            blend = progress**2 * (3. - 2. * progress)
        elif rise < -high_step:
            blend = max(0., (progress - TRANSFER_END) / (1. - TRANSFER_END))
        return self.start_ground + blend * rise


def raised_landing(start, ideal, forward, inward, tip_radius, ground_height, can_land, *, high_step=None):
    """Choose a supported, reachable point near the nominal footprint."""
    floor = min(start[2] - tip_radius, ground_height(*ideal))

    def candidate(advance, inset, min_z, ceiling=math.inf):
        xy = ideal + advance * forward + inset * inward
        z = ground_height(*xy)
        if z < min_z or z >= ceiling:
            return None
        # Allow for tracking error and slip as the tip loads the upper surface.
        rim = (xy + (tip_radius + LIP_CLEARANCE) * axis for axis in (forward, -forward, inward, -inward))
        if any(abs(ground_height(*p) - z) > LEDGE_HEIGHT for p in rim):
            return None
        point = np.array([*xy, z + tip_radius])
        return point if can_land(point) else None

    fallback_ceiling = math.inf
    if high_step is not None:
        # Sweep forward along the innermost lane before trying a wider foothold.
        min_z = start[2] - tip_radius + high_step
        for inset in (.48, .36, .24, .18):
            for advance in (.40, .60, .80, .20):
                point = candidate(advance, inset, min_z)
                if point is not None:
                    return point
        # A distant lid may only be reachable beside the body. Advancing on the
        # current surface gives the next front foot a closer starting point.
        if ground_height(*ideal) < min_z:
            fallback_ceiling = min_z

    for advance in (0., .20, -.20, .40, -.40):
        for inset in (.24, 0., -.24, .48, -.48):
            point = candidate(advance, inset, floor + LEDGE_HEIGHT, fallback_ceiling)
            if point is not None:
                return point
    return None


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
    horizon = distance + max(LEDGE_LOOKAHEAD, 2. * margin)
    samples = np.linspace(0., horizon, math.ceil(horizon / TERRAIN_SAMPLE_SPACING) + 1)
    heights = np.array([ground_height(*(start[:2] + direction * offset)) for offset in samples])
    jumps = np.abs(np.diff(heights))
    ledges = np.flatnonzero(jumps > LEDGE_HEIGHT)
    clearance = margin + .5 * jumps
    ledges = ledges[samples[ledges] <= distance + clearance[ledges]]
    if not ledges.size:
        return None

    # Keep the angled shin, as well as the tip, away from the riser. Try the
    # desired stride, then the closest safe far-side and near-side footholds.
    far = samples[ledges[-1] + 1] + clearance[ledges[-1]]
    near = samples[ledges[0]] - clearance[ledges[0]]
    lateral = np.array([-direction[1], direction[0]])
    first = ledges[0]
    keep_level = (heights[first] > heights[first + 1]
                  and abs(ground_height(*ideal) - heights[0]) < LEDGE_HEIGHT)
    # The lookahead can see a drop beyond a requested foothold on the lid.
    # Keep that step on the upper surface until the footprint crosses the lip.
    offsets = (distance, min(distance, near), 0.) if keep_level else (max(distance, far), far, near)
    for offset in dict.fromkeys(offsets):
        if offset < (0. if keep_level else margin):
            continue
        center = start[:2] + direction * offset
        center_level = ground_height(*center)
        for spread in (0., .12, -.12, .24, -.24):
            xy = center + spread * lateral
            level = ground_height(*xy) if spread else center_level
            if abs(level - center_level) > LEDGE_HEIGHT or (keep_level and abs(level - heights[0]) > LEDGE_HEIGHT):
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

    raise NoReachableLanding(f"no safe reachable landing past {start[:2].round(3)} toward {ideal.round(3)}")
