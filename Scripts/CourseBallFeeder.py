"""Release a loose ball from its side tray as the spider approaches."""
import logging

from termin.geombase import Screw3, Vec3
from termin.physics_fem import FEMRigidBodyComponent
from termin.scene import PythonComponent


class CourseBallFeeder(PythonComponent):
    component_category = "Spider"

    def start(self):
        self._released = False
        self._body = self.entity.get_component(FEMRigidBodyComponent)
        self._spider = self.entity.scene.find_entity_by_name("Spider Body")
        self._tray = self.entity.transform.global_position

    def fixed_update(self, dt):
        if self._released or self._spider.transform.global_position.y > self._tray.y + 2.8:
            return
        self._released = True
        # The feeder gives one horizontal push. Gravity, rolling and impacts take over.
        orientation = self.entity.transform.global_rotation
        push = orientation.inverse_rotate(Vec3(-1.8 if self._tray.x > 0 else 1.8, 0., 0.))
        velocity = self._body.velocity_local
        if not self._body.set_velocity_local(Screw3(velocity.ang, velocity.lin + push)):
            logging.getLogger(__name__).error("Failed to release %s", self.entity.name)
