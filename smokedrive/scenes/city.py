"""The city scenes.

Everyone else follows a script that starts with the run and does not react to our car. In smoke they have their lights
on.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from smokedrive.scenes.actors import ActorState, Obstacle
from smokedrive.scenes.base import SceneSmoke, SmokeScene
from smokedrive.scenes.city_layout import CityLayout
from smokedrive.scenes.city_streets import LANE_WIDTH, LENGTH, STOP_STREET, CityRoad, arc

FINISH_AFTER_HAZARD = 15.0
VISIBILITY = 50.0  # in the scenes' own smoke

# The middle of each lane: cars keep right.
NORTHBOUND, SOUTHBOUND = LANE_WIDTH / 2, -LANE_WIDTH / 2  # x on the street x = 0
WESTBOUND, EASTBOUND = LANE_WIDTH / 2, -LANE_WIDTH / 2  # y on the street y = 0
STOP_WESTBOUND, STOP_EASTBOUND = STOP_STREET + WESTBOUND, STOP_STREET + EASTBOUND
FAR = 320.0


class Drive:
    """A car that follows a path at a speed that may depend on how far it has come."""

    STEP, LONGEST = 0.05, 45.0

    def __init__(self, model: str, path: np.ndarray, speed: float | Callable[[float, float], float]):
        """Work out in advance where the car is at any time."""
        self.model, self.path = model, np.asarray(path, float)
        self.along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self.path, axis=0), axis=1))])
        self.times = np.arange(0.0, self.LONGEST, self.STEP)
        self.distances, self.speeds = np.empty(len(self.times)), np.empty(len(self.times))
        distance = 0.0
        for i, t in enumerate(self.times):
            self.speeds[i] = speed(distance, t) if callable(speed) else speed
            self.distances[i] = distance
            distance += self.speeds[i] * self.STEP

    def pose(self, t: float) -> tuple[float, float, float]:
        """Get the position and heading at a given time."""
        distance = float(np.interp(t, self.times, self.distances))
        (x, y), (x0, y0), (x1, y1) = (self._point(distance + offset) for offset in (0.0, -0.6, 0.6))
        return x, y, math.atan2(y1 - y0, x1 - x0)

    def is_braking(self, t: float) -> bool:
        """Check whether the car slows down."""
        now, soon = (min(int(t / self.STEP) + steps, len(self.times) - 1) for steps in (0, 4))
        return bool(self.speeds[soon] < self.speeds[now] - 0.02)

    def _point(self, distance: float) -> tuple[float, float]:
        """Get the point at a distance along the path."""
        return tuple(float(np.interp(distance, self.along, axis)) for axis in self.path.T)


@dataclass(frozen=True)
class CityScript:
    """One scene.

    title      one line that says what happens
    route      which way our car goes, see CityRoad
    turn_at    point along the route, in metres, from which approach and hazard are measured; where a route turns,
               the turn begins there
    approach   how far before that our car starts
    hazard     metres from there to the event of the scene
    speed      our starting speed in m/s
    traffic    function that lists the moving cars, given where along the route our car starts
    stalled    None, or (model, x, y, heading) of a stalled car with hazard lights
    obstacles  cones and barricades
    smoke      the scene's own smoke
    """

    title: str
    route: str
    turn_at: float
    approach: float
    hazard: float
    speed: float
    traffic: Callable[[float], dict[str, Drive]] = lambda start: {}
    stalled: tuple | None = None
    obstacles: tuple[Obstacle, ...] = ()
    smoke: SceneSmoke = SceneSmoke("even", VISIBILITY)


# ---- traffic ----


def _lead_goes_straight_on(start: float) -> dict[str, Drive]:
    """The car ahead does not turn, and two others cross before our car gets to the corner."""
    x = LENGTH - start
    return {
        "lead": Drive("range_rover", [(x - 13.0, WESTBOUND), (-FAR, WESTBOUND)], 5.6),
        "onc1": Drive("escalade", [(-10.0, EASTBOUND), (FAR, EASTBOUND)], 7.0),
        "onc2": Drive("evoque", [(SOUTHBOUND, 40.0), (SOUTHBOUND, -FAR)], 7.2),
    }


def _lead_turns_off(start: float) -> dict[str, Drive]:
    """The car ahead turns right and uncovers what stands behind it."""
    y, r = start - LENGTH + 14.0, 8.0
    before = EASTBOUND - r
    corner = arc((NORTHBOUND + r, before), r, math.pi, math.pi / 2)
    path = [[(NORTHBOUND, y), (NORTHBOUND, before)], corner[1:], [(FAR, EASTBOUND)]]
    turn = before - y + 6.3

    def speed(distance: float, t: float) -> float:
        """Slow down for the corner and speed up again."""
        share = min(1.0, abs(distance - turn) / 22.0)
        return 4.2 + (7.3 - 4.2) * share * share * (3 - 2 * share)

    return {
        "lead": Drive("range_rover", np.concatenate(path), speed),
        "onc1": _southbound("escalade", 135.0, 7.5),
        "onc2": _southbound("evoque", 215.0, 7.5),
    }


def _lead_keeps_going(start: float) -> dict[str, Drive]:
    """The car ahead stays ahead and gets a little slower."""
    path = [(NORTHBOUND, start - LENGTH + 14.0), (NORTHBOUND, FAR)]
    return {
        "lead": Drive("range_rover", path, lambda distance, t: 7.3 - 0.4 * min(1.0, t / 12.0)),
        "onc3": _southbound("rr", 95.0, 7.5),
        "onc1": _southbound("escalade", 215.0, 7.5),
    }


def _cross_traffic_then_free(start: float) -> dict[str, Drive]:
    """One car from each side passes in front of the stop sign."""
    return {
        "cross1": _eastbound("tahoe", -62.0, 8.0),
        "cross2": _westbound("rrs", 95.0, 7.5),
        "onc1": _southbound("escalade", STOP_STREET + 150.0, 7.0),
    }


def _busy_cross_traffic(start: float) -> dict[str, Drive]:
    """Cars from both sides, two of them in the lane that our car wants to turn into."""
    return {
        "cross1": _eastbound("tahoe", -70.0, 8.0),
        "cross2": _westbound("rrs", 88.0, 8.0),
        "cross3": _westbound("c300", 150.0, 8.0),
        "onc1": _southbound("escalade", STOP_STREET + 160.0, 7.0),
    }


def _convoy(start: float) -> dict[str, Drive]:
    """Three cars in a row block the junction from about 5.5 to 12.5 s."""
    models = {"cross1": ("tahoe", -36.0), "cross2": ("rrs", -48.0), "cross3": ("c300", -60.0)}
    return {
        role: Drive(model, [(x, STOP_EASTBOUND), (250.0, STOP_EASTBOUND)], 6.0) for role, (model, x) in models.items()
    }


def _southbound(model: str, y: float, speed: float) -> Drive:
    """Make a car that comes towards us on our street."""
    return Drive(model, [(SOUTHBOUND, y), (SOUTHBOUND, -FAR)], speed)


def _eastbound(model: str, x: float, speed: float) -> Drive:
    """Make a car on the street with the stop signs that comes from the left."""
    return Drive(model, [(x, STOP_EASTBOUND), (FAR, STOP_EASTBOUND)], speed)


def _westbound(model: str, x: float, speed: float) -> Drive:
    """Make a car on the street with the stop signs that comes from the right."""
    return Drive(model, [(x, STOP_WESTBOUND), (-FAR, STOP_WESTBOUND)], speed)


CONES = tuple(
    Obstacle(f"cone{k}", "cone", x, y, 0.0, 0.55, 0.55)
    for k, (x, y) in enumerate(((0.35, 24.0), (2.85, 31.0), (0.35, 38.0), (2.85, 45.0)))
)
BARRICADE = Obstacle("barricade", "barricade", -25.0, STOP_WESTBOUND, math.radians(35.0), 3.2, 0.6)

THINNER_SMOKE = SceneSmoke("even", 75.0)

# The columns that every scene has are kept on one line.
# fmt: off
SCENES = {
    "019_right_turn_into_stalled_car": CityScript(
        "Right turn into a street with a stalled car just past the corner",
        route="right", turn_at=240.35, approach=45.0, hazard=37.2, speed=5.5,
        traffic=_lead_goes_straight_on,
        stalled=("ct5", 1.75, 31.65, math.pi / 2 + 0.04),
    ),
    "020_stop_then_left_cross_traffic": CityScript(
        "Stop sign, cross traffic from both sides, left turn",
        route="stop_left", turn_at=193.0, approach=45.0, hazard=60.0, speed=7.0,
        traffic=_busy_cross_traffic,
    ),
    "021_lead_turns_off_reveals_stalled_car": CityScript(
        "Car ahead turns off at the junction and uncovers a stalled car",
        route="straight", turn_at=240.0, approach=55.0, hazard=36.0, speed=7.5,
        traffic=_lead_turns_off,
        stalled=("ct5", 1.75, 26.0, math.pi / 2 - 0.03),
    ),
    "022_stop_then_right_into_stalled_car": CityScript(
        "Stop sign, cross traffic, right turn into a street with a stalled car",
        route="stop_right", turn_at=190.35, approach=45.0, hazard=39.2, speed=7.0,
        traffic=_cross_traffic_then_free,
        stalled=("ct5", 33.65, STOP_STREET - 1.75, 0.04),
    ),
    "023_following_a_car": CityScript(
        "Following a car, nothing in the lane",
        route="straight", turn_at=240.0, approach=55.0, hazard=200.0, speed=7.5,
        traffic=_lead_keeps_going,
    ),
    "046_blind_right_turn_into_cones": CityScript(
        "Blind right turn into a row of cones",
        route="right", turn_at=240.35, approach=45.0, hazard=27.0, speed=5.5,
        obstacles=CONES,
    ),
    "047_crossing_convoy": CityScript(
        "Three cars in a row cross the junction",
        route="straight", turn_at=140.0, approach=45.0, hazard=0.0, speed=5.0,
        traffic=_convoy,
        smoke=THINNER_SMOKE,
    ),
    "048_left_turn_to_barricade": CityScript(
        "Left turn towards a barricade and a stalled car",
        route="stop_left", turn_at=193.0, approach=45.0, hazard=28.0, speed=5.5,
        stalled=("ct5", -38.0, STOP_WESTBOUND, math.pi),
        obstacles=(BARRICADE,),
        smoke=THINNER_SMOKE,
    ),
}
# fmt: on


class CityScene(SmokeScene):
    """One scene in the city."""

    family = "city"
    stop_after = 15.0  # nobody should be cut off while waiting at a stop sign

    def __init__(self, name: str, lights_on: bool = False):
        """Set up a scene. The others have their lights on in smoke."""
        self.name = name
        self.script = script = SCENES[name]
        self.lights_on = lights_on
        self.road = CityRoad(script.route)
        self.start_speed = script.speed
        self.ego_start = script.turn_at - script.approach
        self.bank_from = self.ego_start + 25.0  # for the "50m_wall" level
        self.hazard_s = script.turn_at + script.hazard
        self.finish_s = self.hazard_s + FINISH_AFTER_HAZARD
        self.on_road = (-5.7, 5.7)  # from kerb to kerb
        self.give_up = (-9.3, 9.3)  # past the sidewalk
        self.obstacles = script.obstacles
        self.traffic = script.traffic(self.ego_start)

    @cached_property
    def layout(self) -> CityLayout:
        """Where buildings, trees and parked cars stand."""
        return CityLayout(self.road)

    def actors(self, t: float) -> list[ActorState]:
        """List all road users at a given time."""
        everyone = []
        if self.script.stalled:
            model, *pose = self.script.stalled
            everyone.append(self._at("stalled", model, *pose, {"hazard": t % 1.0 < 0.5}))
        for role, car in self.traffic.items():
            lights = {"head": self.lights_on, "tail": self.lights_on}
            if role == "lead":
                lights["brake"] = car.is_braking(t)
            everyone.append(self._at(role, car.model, *car.pose(t), lights))
        return everyone

    def _at(self, role: str, model: str, x: float, y: float, yaw: float, lights: dict) -> ActorState:
        """Put a road user at a point in the city."""
        s, lateral = self.road.project(x, y)
        return ActorState(role, model, float(s), float(lateral), x, y, 0.0, yaw, lights)

    # ---- smoke, in the form that smoke/mountain_smoke.py expects ----


def load(name: str, condition: str = "clear") -> CityScene:
    """Create one of the scenes. The others switch their lights on when there is smoke."""
    return CityScene(name, lights_on=condition != "clear")
