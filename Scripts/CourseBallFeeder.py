"""Release a loose ball from its side tray as the spider approaches."""
import logging

from termin.geombase import Screw3, Vec3
from termin.inspect import InspectField
from termin.physics_fem import FEMRigidBodyComponent
from termin.scene import PythonComponent


class CourseBallFeeder(PythonComponent):
    component_category = "Spider"

    inspect_fields = {
        "trigger_distance": InspectField(path="trigger_distance", label="Release distance (m)",
                                        kind="float", min=0., step=.1),
    }

    def __init__(self):
        super().__init__()
        self.trigger_distance = 2.8

    def start(self):
        self._released = False
        self._body = self.entity.get_component(FEMRigidBodyComponent)
        self._spiders = [e for e in self.entity.scene.get_all_entities() if e.name == "Spider Body"]
        if not self._spiders:
            raise RuntimeError(f"No spider found for {self.entity.name}")
        self._tray = self.entity.transform.global_position

    def fixed_update(self, dt):
        if self._released or all(body.transform.global_position.y > self._tray.y + self.trigger_distance
                                 for body in self._spiders):
            return
        self._released = True
        # The feeder gives one horizontal push. Gravity, rolling and impacts take over.
        orientation = self.entity.transform.global_rotation
        push = orientation.inverse_rotate(Vec3(-1.8 if self._tray.x > 0 else 1.8, 0., 0.))
        velocity = self._body.velocity_local
        if not self._body.set_velocity_local(Screw3(velocity.ang, velocity.lin + push)):
            logging.getLogger(__name__).error("Failed to release %s", self.entity.name)
