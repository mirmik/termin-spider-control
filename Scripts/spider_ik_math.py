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


def bounded_leg_step(angles, targets, positions, jacobians, nominal, limits, *, max_step, posture_gain):
    """Redistribute Cartesian tracking to the free joints when a joint hits a stop."""
    error = targets - positions
    lower = np.maximum(limits[:, :, 0] - angles, -max_step)
    upper = np.minimum(limits[:, :, 1] - angles, max_step)
    step = np.zeros_like(angles)
    free = np.ones_like(angles, dtype=bool)
    for _ in range(3):
        active = jacobians * free[:, None, :]
        jt = active.transpose(0, 2, 1)
        bias = posture_gain * (nominal - angles) * free
        rhs = error - (jacobians @ (step + bias)[:, :, None])[:, :, 0]
        trial = step + bias + (jt @ np.linalg.solve(active @ jt + .03**2 * np.eye(3), rhs[:, :, None]))[:, :, 0]
        clipped = np.clip(trial, lower, upper)
        excess = np.abs(trial - clipped)
        joint = np.argmax(excess, axis=1)
        rows = np.flatnonzero(excess.max(axis=1) > 1.e-8)
        if not len(rows):
            break
        step[rows, joint[rows]] = clipped[rows, joint[rows]]
        free[rows, joint[rows]] = False
    return angles + clipped
