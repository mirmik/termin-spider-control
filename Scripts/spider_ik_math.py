"""Solver-neutral kinematics used by the spider pose controller."""

from __future__ import annotations

import math

import numpy as np


def rotation_xyz(euler_radians: np.ndarray) -> np.ndarray:
    x, y, z = (float(value) for value in euler_radians)
    cx, sx = math.cos(x), math.sin(x)
    cy, sy = math.cos(y), math.sin(y)
    cz, sz = math.cos(z), math.sin(z)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def hierarchical_leg_step(
    coordinates: np.ndarray,
    targets: np.ndarray,
    positions: np.ndarray,
    jacobians: np.ndarray,
    nominal_coordinates: np.ndarray,
    *,
    damping: float,
    posture_gain: float,
    max_step: float,
) -> tuple[np.ndarray, float]:
    """Damped Cartesian tracking with a secondary posture task for each leg."""
    residual = targets - positions
    posture = posture_gain * (nominal_coordinates - coordinates)
    jt = jacobians.transpose(0, 2, 1)
    regularized = jacobians @ jt + np.eye(3) * damping**2
    # J# e + (I - J# J) posture = posture + J# (e - J posture).
    rhs = residual[..., None] - jacobians @ posture[..., None]
    step = posture + (jt @ np.linalg.solve(regularized, rhs))[..., 0]
    return coordinates + np.clip(step, -max_step, max_step), float(np.max(np.abs(residual)))
