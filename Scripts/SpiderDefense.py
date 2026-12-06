"""Player-operated arcade catapult and gate-defense round."""

import math

from termin.base import Action, Key
from termin.geombase import Pose3, Screw3, Vec3
from termin.input import InputComponent
from termin.physics_fem import FEMRigidBodyComponent

from .SpiderCargo import GAIT_STALLED


GATE_Y = -7.5
DECK_HALF_WIDTH = 5.2
TOWER_X = -13.
RACK_Y = (0., 1.15, 2.30, -1.15, -2.30, -3.45, 3.45)
RAIDERS = ("Spider Generator", "Rear guard")
ROUND_SECONDS = 40
RELOAD_SECONDS = 1.8
ARM_REST = .38


class SpiderDefenseComponent(InputComponent):
    component_category = "Spider"
    default_input_priority = 20

    def start(self):
        find = self.entity.scene.find_entity_by_name
        self.drivers = [find(name).get_python_component("SpiderCargoComponent") for name in RAIDERS]
        self.balls = [find(f"Pulse {i + 1}") for i in range(len(RACK_Y))]
        self.ball_bodies = [ball.get_component(FEMRigidBodyComponent) for ball in self.balls]
        self.turret = find("Catapult carriage").transform
        self.arm = find("Throwing arm").transform
        self.cursor = find("Aim marker")
        self.board = find("Defense readout").get_tc_component("WorldTextComponent")
        self.phase = "Ready"
        self.results = [None] * len(self.drivers)
        self.shots = 0
        self.angle = 0.
        self.turn_keys = set()
        self.elapsed = self.cooldown = self.clock = 0.
        self._last_text = None
        self.arm.set_local_rotation(Pose3.rotateY(ARM_REST).ang)
        self._aim()
        self._display()

    def on_key(self, event):
        if event.key in (Key.A.value, Key.LEFT.value, Key.D.value, Key.RIGHT.value):
            if event.action == Action.RELEASE.value:
                self.turn_keys.discard(event.key)
            else:
                self.turn_keys.add(event.key)
            event.handled = True
        elif event.key == Key.SPACE.value and event.action == Action.PRESS.value:
            if self.phase == "Ready":
                self.phase = "Defending"
            elif self.phase == "Defending" and self.cooldown <= 0. and self.shots < len(self.balls):
                self._fire()
            self._display()
            event.handled = True

    def _aim(self):
        slot = min(self.shots, len(RACK_Y) - 1)
        self.turret.set_local_position(Vec3(TOWER_X, RACK_Y[slot], 0.))
        self.turret.set_local_rotation(Pose3.rotateZ(self.angle).ang)
        y = RACK_Y[slot] - TOWER_X * math.tan(self.angle)
        self.cursor.transform.set_global_position(Vec3(0., y, .045))

    def _fire(self):
        ball = self.balls[self.shots]
        # An arcade launch impulse; the physical world owns the ball from here.
        launch = Vec3(10.5 * math.cos(self.angle), 10.5 * math.sin(self.angle), 6.05)
        local = ball.transform.global_rotation.inverse_rotate(launch)
        if not self.ball_bodies[self.shots].set_velocity_local(Screw3(Vec3.zero(), local)):
            self.phase = "Physics error"
            self._display()
            raise RuntimeError(f"Could not release {ball.name}")
        self.shots += 1
        self.cooldown = RELOAD_SECONDS
        self.cursor.set_visible(False)

    def fixed_update(self, dt):
        self.clock += dt
        if self.clock < .016:
            return
        dt, self.clock = self.clock, 0.
        if self.phase not in ("Ready", "Defending"):
            return
        if any(driver.status == "Physics unavailable" for driver in self.drivers):
            self.phase = "Physics error"
            self._display()
            return
        if self.cooldown > 0.:
            self.cooldown = max(0., self.cooldown - dt)
            phase = 1. - self.cooldown / RELOAD_SECONDS
            self.arm.set_local_rotation(Pose3.rotateY(ARM_REST - 1.05 * math.sin(math.pi * phase)).ang)
            if self.cooldown == 0.:
                self.cursor.set_visible(self.shots < len(self.balls))
                self._aim()
        elif self.shots < len(self.balls):
            left = bool(self.turn_keys & {Key.A.value, Key.LEFT.value})
            right = bool(self.turn_keys & {Key.D.value, Key.RIGHT.value})
            if left != right:
                self.angle = max(-.53, min(.53, self.angle + (left - right) * .55 * dt))
                self._aim()
        if self.phase == "Defending":
            self.elapsed += dt
            for i, driver in enumerate(self.drivers):
                if self.results[i] is not None:
                    continue
                pos = driver._body.transform.global_position
                if pos.y <= GATE_Y:
                    self.results[i] = "escaped"
                elif abs(pos.x) > DECK_HALF_WIDTH and pos.z < 0.:
                    self.results[i] = "off bridge"
                elif driver.status in ("Down", *GAIT_STALLED):
                    driver._recovery_requested = True
                elif self.elapsed > i * 3. and driver._anchored:
                    driver.heading = 0.
                    driver.speed = driver.speed_limit
                if self.results[i] is not None:
                    driver.speed = 0.
            if all(self.results) or self.elapsed >= ROUND_SECONDS:
                self.phase = "Breached" if "escaped" in self.results else "Held"
                for driver in self.drivers:
                    driver.speed = 0.
                self.cursor.set_visible(False)
        self._display()

    def _display(self):
        if self.phase == "Ready":
            text = "GATE DEFENSE   /   SPACE TO START"
        elif self.phase == "Defending":
            text = (f"GATE   {max(0, math.ceil(ROUND_SECONDS - self.elapsed))}s     "
                    f"THROUGH   {self.results.count('escaped')}/{len(RAIDERS)}     "
                    f"ORBS   {len(self.balls) - self.shots}")
        elif self.phase == "Physics error":
            text = "PHYSICS OFFLINE"
        else:
            text = f"GATE {self.phase.upper()}     THROUGH   {self.results.count('escaped')}/{len(RAIDERS)}"
        if text != self._last_text:
            self.board.set_field("text", text)
            self._last_text = text
