"""Start, steer and time a head-to-head race in one physical world."""
import logging
import math

from termin.inspect import InspectField
from termin.scene import PythonComponent

from .SpiderCargo import GAIT_STALLED, wrap

log = logging.getLogger(__name__)

# Racing line, longitudinal position, clear half-width and checkpoint type.
GATES = ((-.9, -8., 3.35, "chicane"), (1.55, -19., 3.40, "chicane"),
         (-1.35, -28., 3.35, "chicane"), (0., -36., 5.65, "straight"),
         (0., -48., 5.65, "roller"), (0., -60., 5.65, "roller"), (0., -74., 5.65, "timber"),
         (1.7, -86., 3.8, "bridge"), (1.7, -98., 3.8, "bridge"),
         (-1.7, -104., 3.8, "bridge"), (-1.7, -111., 3.8, "bridge"),
         (0., -117., 3.8, "bridge"), (1.25, -127., 3.35, "chicane"),
         (-1.55, -136., 3.4, "chicane"), (0., -144., 5.65, "finish"))
ROLLERS = {-48.: 1., -60.: -1.}
RELEASE_DISTANCE = 4.7
PENDULUMS = ((-1., -95.), (1., -108.))
LANE = 2.15
HALF_WIDTH = 5.65
START_PACE = 1.25
PASSING_OFFSET = 1.05
ROLLER_CLEARANCE = 2.8  # Space for the feet and the ball.
MAX_ROLLER_WAIT = 6.  # Simulation seconds from first yielding.


class SpiderRaceComponent(PythonComponent):
    component_category = "Spider"
    inspect_fields = {
        "result": InspectField(path="result", label="Race result", kind="string",
                               read_only=True, is_serializable=False),
    }

    def start(self):
        from termin.physics_fem import FEMRigidBodyComponent

        scene = self.entity.scene
        self.drivers = [scene.find_entity_by_name(name).get_python_component("SpiderCargoComponent")
                        for name in ("Spider Generator", "Computer Spider")]
        self._board = scene.find_entity_by_name("Race board").get_tc_component("WorldTextComponent")
        self.rollers = {y: scene.find_entity_by_name(f"Roller {abs(int(y))}") for y in ROLLERS}
        self._roller_bodies = {y: ball.get_component(FEMRigidBodyComponent) for y, ball in self.rollers.items()}
        self._yield_until = [{}, {}]
        self.elapsed = 0.
        self.started = False
        self.result = "W  /  START"
        self.finish = [None, None]
        self.gate = [0, 0]
        self._clock = 0.
        self._last_y = [0., 0.]
        self._shown = None

    def driving_target(self, racer, pos, pace):
        x, y, _, kind = GATES[self.gate[racer]]
        offset = PASSING_OFFSET if racer else -.45
        if kind in ("straight", "finish"):
            offset = LANE if racer else -LANE
        elif kind == "bridge":
            offset = 0.
            pace = min(pace, .95)
        elif kind == "roller":
            return self._roller_target(racer, pos, x + offset, y, pace)
        return x + offset, y, pace

    def _roller_target(self, racer, pos, target_x, y, pace):
        ball = self.rollers[y].transform
        centre = ball.global_position
        velocity = ball.global_rotation.rotate(self._roller_bodies[y].velocity_local.lin)
        if abs(centre.y - y) > ROLLER_CLEARANCE or pos.y < centre.y - ROLLER_CLEARANCE:
            return target_x, y, pace

        side = ROLLERS[y]
        # During a normal launch, wait at the painted line for the crossing to clear.
        if side * velocity.x < -.2:
            if side * centre.x <= -ROLLER_CLEARANCE or not 0. < pos.y - y < RELEASE_DISTANCE - .1:
                return target_x, y, pace
            deadline = self._yield_until[racer].setdefault(y, self.elapsed + MAX_ROLLER_WAIT)
            if self.elapsed < deadline:
                return target_x, y, 0.

        if abs(centre.x - target_x) < ROLLER_CLEARANCE:
            # Use the nearest clear side that leaves room for the legs beside the launch ramp.
            options = (centre.x - side * ROLLER_CLEARANCE, centre.x + side * ROLLER_CLEARANCE)
            bypass = min((x for x in options if -HALF_WIDTH < side * x <= 2.),
                         key=lambda x: abs(x - target_x))
            return bypass, centre.y + 2., min(.70, pace)
        return target_x, y, pace

    def fixed_update(self, dt):
        self._clock += dt
        if self._clock < .025:
            return
        dt, self._clock = self._clock, 0.
        player, bot = self.drivers
        if not self.started:
            if player.speed <= 0. or not all(d._anchored for d in self.drivers):
                return
            player.speed = max(START_PACE, player.speed)
            self.started = True
            self._last_y = [d._body.transform.global_position.y for d in self.drivers]
        self.elapsed += dt
        for index, driver in enumerate(self.drivers):
            pos = driver._body.transform.global_position
            if self.finish[index] is None:
                cx, gy, half_width, kind = GATES[self.gate[index]]
                if kind == "bridge":
                    cx = 0.
                last = self._last_y[index]
                if (pos.y <= gy < last and abs(pos.x - cx) < half_width
                        and (kind != "bridge" or pos.z > 1.)):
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
            if bot.status == "Down" or bot.status in GAIT_STALLED:
                bot._recovery_requested = True
            elif bot.status in ("Parked", "Walking"):
                x, y, pace = self.driving_target(1, pos, bot.speed_limit)
                desired = math.atan2(x - pos.x, max(1.5, pos.y - y))
                bot.heading = bot._limit_heading(desired)
                bot.speed = pace * max(.25, math.cos(wrap(desired - bot._forward_heading)))

        if any(t is not None for t in self.finish):
            winner = min((t, i) for i, t in enumerate(self.finish) if t is not None)[1]
            self.result = f"{('YOU WIN', 'CPU WINS')[winner]}   {self.finish[winner]:.2f} s"
        else:
            lead = self._last_y[1] - self._last_y[0]
            distance = max(0., -self._last_y[0])
            self.result = f"{'1/2' if lead >= 0 else '2/2'}    {distance:.0f}/{-GATES[-1][1]:.0f} m    {self.elapsed:.1f} s"
        if self.result != self._shown and self._board is not None:
            self._board.set_field("text", self.result)
            self._shown = self.result
