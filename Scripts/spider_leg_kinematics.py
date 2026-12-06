"""Foot positions and joint sensitivities in the spider body frame."""

import numpy as np

from termin.physics_fem import FEMArticulationComponent

from .spider_ik_math import hierarchical_leg_step


LEG_LABELS = ("Front Left", "Front Right", "Middle Left", "Middle Right", "Rear Left", "Rear Right")


def robot_parts(generator):
    parts = {}
    pending = list(generator.children())
    while pending:
        part = pending.pop()
        parts[part.name] = part
        pending.extend(part.children())
    return parts


class SpiderLegKinematics:
    def __init__(self, body, parts):
        self.body = body
        self.owner = body.get_component(FEMArticulationComponent)
        if self.owner is None or not self.owner.initialized:
            raise RuntimeError(f"IK requires an initialized articulation on {body.name}")
        model = self.owner.articulation
        names = model.unit_names
        units = []
        self.points = []
        # The FEM articulation uses the rigid child of each joint as its unit frame.
        for label in LEG_LABELS:
            links = [f"{label} {suffix}" for suffix in ("Coxa Link", "Femur", "Tibia")]
            if any(names.count(name) != 1 for name in links):
                raise ValueError(f"Missing or ambiguous articulation unit for {label}")
            units.append([names.index(name) for name in links])
            # Compose the authored contact offset locally so recapturing stance
            # after a fall gives exactly the same material point.
            contact = parts[f"{label} Foot Contact"].transform
            point = contact.local_position()
            parent = contact.parent
            while parent is not None and parent.entity.runtime_id != parts[links[-1]].runtime_id:
                point = parent.local_pose().transform_point(point)
                parent = parent.parent
            if parent is None:
                raise ValueError(f"{label} Foot Contact is outside its tibia")
            self.points.append(tuple(point))
        self.units = np.asarray(units)
        self.columns = self.units + (model.dof_count - model.unit_count)

    def evaluate(self, angles, legs=range(len(LEG_LABELS))):
        """Query trial angles in radians without moving the physical spider."""
        model = self.owner.articulation
        q = np.array(model.coordinates)
        q[self.units[list(legs)]] = angles
        trial = q.tolist()
        base = self.body.transform.global_pose
        world_to_body = np.asarray(base.rotation_matrix()).T
        origin = np.asarray(tuple(base.lin))
        positions = []
        jacobians = []
        for leg in legs:
            unit = int(self.units[leg, 2])
            point, jacobian = model.point_kinematics(unit, self.points[leg], coordinates=trial)
            positions.append(world_to_body @ (point - origin))
            jacobians.append(world_to_body @ jacobian[:, self.columns[leg]])
        return np.asarray(positions), np.asarray(jacobians)

    def step(self, angles, targets, nominal, *, damping, posture_gain, max_step):
        positions, jacobians = self.evaluate(angles)
        return hierarchical_leg_step(angles, targets, positions, jacobians, nominal,
                                     damping=damping, posture_gain=posture_gain, max_step=max_step)
