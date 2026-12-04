"""Start, steer and time a head-to-head race in one physical world."""
import logging
import math

from termin.inspect import InspectField
from termin.scene import PythonComponent

from .SpiderCargo import GAIT_STALLED, wrap

log = logging.getLogger(__name__)

# Each gate spans the road. Its centre also guides the computer's racing line.
GATES = ((1.2, -9.), (-1.2, -21.), (0., -33.))
LANE = 2.45
HALF_WIDTH = 5.65
BOT_PACE = .67


class SpiderRaceComponent(PythonComponent):
    component_category = "Spider"
    inspect_fields = {
        "result": InspectField(path="result", label="Race result", kind="string",
                               read_only=True, is_serializable=False),
    }

    def start(self):
        scene = self.entity.scene
        self.drivers = [scene.find_entity_by_name(name).get_python_component("SpiderCargoComponent")
                        for name in ("Spider Generator", "Computer Spider")]
        self._board = scene.find_entity_by_name("Race board").get_tc_component("WorldTextComponent")
        self.elapsed = 0.
        self.started = False
        self.result = "W  /  START"
        self.finish = [None, None]
        self.gate = [0, 0]
        self._clock = 0.
        self._last_y = [0., 0.]
        self._shown = None

    def fixed_update(self, dt):
        self._clock += dt
        if self._clock < .025:
            return
        dt, self._clock = self._clock, 0.
        player, bot = self.drivers
        if not self.started:
            if player.speed <= 0. or not all(d._anchored for d in self.drivers):
                return
            player.speed = max(.60, player.speed)
            self.started = True
            self._last_y = [d._body.transform.global_position.y for d in self.drivers]
        self.elapsed += dt
        for index, driver in enumerate(self.drivers):
            pos = driver._body.transform.global_position
            if self.finish[index] is None:
                cx, gy = GATES[self.gate[index]]
                last = self._last_y[index]
                if pos.y <= gy < last and abs(pos.x - cx) < HALF_WIDTH:
                    self.gate[index] += 1
                    if self.gate[index] == len(GATES):
                        self.finish[index] = self.elapsed - dt * (gy - pos.y) / (last - pos.y)
                        driver.race_finished = True
                        driver.speed = 0.
                        driver.heading = driver._forward_heading
                        log.info("%s finished in %.2f s", ("Player", "Computer")[index], self.finish[index])
            self._last_y[index] = pos.y

        if self.finish[1] is None:
            pos = bot._body.transform.global_position
            cx, gy = GATES[self.gate[1]]
            if bot.status == "Down" or bot.status in GAIT_STALLED:
                bot._recovery_requested = True
            elif bot.status in ("Parked", "Walking"):
                # Aim beyond the gate to keep steering smooth as the body crosses its line.
                desired = math.atan2(cx + LANE - pos.x, max(1.5, pos.y - gy))
                bot.heading = bot._limit_heading(desired)
                bot.speed = BOT_PACE * max(.25, math.cos(wrap(desired - bot._forward_heading)))

        if any(t is not None for t in self.finish):
            winner = min((t, i) for i, t in enumerate(self.finish) if t is not None)[1]
            self.result = f"{('YOU WIN', 'CPU WINS')[winner]}   {self.finish[winner]:.2f} s"
        else:
            lead = self._last_y[1] - self._last_y[0]
            self.result = f"{'1/2' if lead >= 0 else '2/2'}    {self.elapsed:.1f} s"
        if self.result != self._shown and self._board is not None:
            self._board.set_field("text", self.result)
            self._shown = self.result
