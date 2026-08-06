"""Solver-neutral kinematics used by the spider pose controller."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class LegGeometry:
    attachment: np.ndarray
    side: float
    coxa_length: float
    femur_length: float
    tibia_length: float


def rotation_xyz(euler_radians: np.ndarray) -> np.ndarray:
    x, y, z = (float(value) for value in euler_radians)
    cx, sx = math.cos(x), math.sin(x)
    cy, sy = math.cos(y), math.sin(y)
    cz, sz = math.cos(z), math.sin(z)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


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


def hierarchical_leg_step(
    coordinates: np.ndarray,
    targets: np.ndarray,
    geometries: tuple[LegGeometry, ...],
    nominal_coordinates: np.ndarray,
    *,
    damping: float,
    posture_gain: float,
    max_step: float,
) -> tuple[np.ndarray, float]:
    """Solve all stance-foot tasks together, then posture in their null space."""
    leg_count = len(geometries)
    if coordinates.shape != (leg_count, 3) or targets.shape != (leg_count, 3):
        raise ValueError("coordinates and targets must have shape (leg_count, 3)")

    jacobian = np.zeros((leg_count * 3, leg_count * 3), dtype=float)
    residual = np.zeros(leg_count * 3, dtype=float)
    for index, geometry in enumerate(geometries):
        row = slice(index * 3, index * 3 + 3)
        jacobian[row, row] = leg_jacobian(coordinates[index], geometry)
        residual[row] = targets[index] - leg_forward(coordinates[index], geometry)

    regularized = jacobian @ jacobian.T + np.eye(leg_count * 3) * damping * damping
    pseudo_inverse = jacobian.T @ np.linalg.solve(regularized, np.eye(leg_count * 3))
    primary = pseudo_inverse @ residual
    null_space = np.eye(leg_count * 3) - pseudo_inverse @ jacobian
    posture = posture_gain * (nominal_coordinates.reshape(-1) - coordinates.reshape(-1))
    step = primary + null_space @ posture
    step = np.clip(step, -max_step, max_step)
    updated = coordinates + step.reshape(leg_count, 3)
    return updated, float(np.max(np.abs(residual)))
