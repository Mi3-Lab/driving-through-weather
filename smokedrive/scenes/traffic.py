"""The traffic on the highways: what the other cars do in each kind of scene.

Every function here describes one moment. Distances are metres ahead of the place where our car starts, times are
seconds since the start of the run. "Left" is the passing lane next to ours.
"""

import math
from typing import TYPE_CHECKING

from smokedrive.scenes.actors import FACING_US, ActorState, place
from smokedrive.scenes.highway_road import OUR_LANE
from smokedrive.scenes.timing import smoothstep

if TYPE_CHECKING:
    from smokedrive.scenes.highway import HighwayScene

LETTERS = "abcdefgh"
CAR_POOL = ("mazda3", "c300", "rr", "c200", "escalade", "evoque", "tahoe", "jeep", "explorer", "range_rover", "rrs")


class Traffic:
    """Collects the road users of one moment."""

    def __init__(self, scene: "HighwayScene", t: float):
        """Start with an empty road."""
        self.scene, self.script, self.road, self.t = scene, scene.script, scene.road, t
        self.ours = self.road.lane_centre
        self.left = -self.road.lane_offset(OUR_LANE - 1)
        self.actors: list[ActorState] = []

    def models(self, group: str) -> list[str]:
        """Get the car models of a group."""
        return self.script.cars[group].split()

    def add(
        self,
        role: str,
        ahead: float,
        lateral: float,
        angle: float = 0.0,
        model: str | None = None,
        engine: bool = True,
        brake: bool = False,
        hazard: bool = False,
        **lights: bool,
    ):
        """Put a car on the road. Its hazard lights blink once a second."""
        first, last = self.road.s[0] + 2.0, self.road.s[-1] - 2.0
        s = min(max(self.scene.ego_start + ahead, first), last)
        lights |= {"head": engine, "tail": engine, "brake": brake, "hazard": hazard and self.t % 1.0 < 0.5}
        self.actors.append(place(self.road, role, model or self.script.cars[role], s, lateral, angle, lights))

    def wander(self, k: int) -> float:
        """Get how far car number k is from the middle of its lane, as nobody drives exactly there."""
        return 0.16 * math.sin(0.23 * self.t + 1.9 * k) + 0.08 * math.sin(2.1 * k)

    def shift(self, k: int, most: float) -> float:
        """Let car number k start elsewhere than in the scene that this one is a variation of."""
        return most * math.sin(1.7 * self.script.number + 2.3 * k) if self.script.variation else 0.0

    def passing(self, *cars: tuple[float, float]):
        """Add cars in the left lane, given as (distance ahead, speed)."""
        for k, (ahead, speed) in enumerate(cars):
            start = ahead + self.shift(k + 9, 9.0)
            self.add(
                f"left_{LETTERS[k]}", start + speed * self.t, self.left + self.wander(k), model=self.models("left")[k]
            )

    def oncoming(self, *cars: tuple[float, float]):
        """Add cars on the other side of the highway, given as (distance ahead, speed)."""
        lanes = self.road.section.lanes
        for k, (ahead, speed) in enumerate(cars):
            lane = k % lanes if lanes == 2 else (2 * k + 1) % 3
            lateral = self.road.lane_offset(lane) + 0.12 * math.sin(1.7 * k)
            start = ahead + self.shift(k, 45.0)
            self.add(f"on_{LETTERS[k]}", start - speed * self.t, lateral, FACING_US, model=self.models("on")[k])


# ---- how a car slows down ----


def brake_to_stop(ahead: float, speed: float, stop: float, begin: float, t: float) -> tuple[float, bool, float]:
    """Drive steadily, then brake evenly to a stop at a given place.

    Gives the position, whether the car has started to brake, and for how long it has been standing.
    """
    brakes_at = ahead + speed * begin
    duration = 2 * (stop - brakes_at) / speed
    if t <= begin:
        return ahead + speed * t, False, 0.0
    u = min(t - begin, duration)
    return brakes_at + speed * u - 0.5 * speed / duration * u * u, True, t - begin - duration


def braking_begin(ahead: float, speed: float, stop: float, deceleration: float) -> float:
    """Find out when a car has to start braking to stop at a given place."""
    return (stop - speed**2 / (2 * deceleration) - ahead) / speed


def slow_down(
    ahead: float, speed: float, slow_speed: float, zone: tuple[float, float], t: float, step: float = 0.05
) -> tuple[float, bool]:
    """Slow down gradually between two places. Gives the position and whether the car is slowing down now."""
    x, (first, last) = float(ahead), zone
    for _ in range(round(max(t, 0.0) / step)):
        x += (speed + (slow_speed - speed) * smoothstep((x - first) / (last - first))) * step
    return x, first < x < last


# ---- the kinds of scenes ----


def empty_road(traffic: Traffic):
    """Nobody else is there."""


def stalled_car(traffic: Traffic):
    """A car stands in our lane with its hazard lights on. The left lane is in use."""
    traffic.add("stalled", traffic.script.hazard, traffic.ours - 0.25, 0.035, engine=False, hazard=True)
    traffic.passing((20.0, 27.0), (120.0, 26.0), (-35.0, 28.5), (215.0, 25.5))
    traffic.oncoming((520.0, 27.0), (640.0, 29.5), (790.0, 28.0), (905.0, 27.5), (1050.0, 29.0))


def stalled_car_free_left_lane(traffic: Traffic):
    """A car stands in our lane, and only one other car passes it."""
    traffic.add("stalled", traffic.script.hazard, traffic.ours - 0.2, 0.03, engine=False, hazard=True)
    traffic.passing((-70.0, 27.0))
    traffic.oncoming((560.0, 28.0), (820.0, 29.5), (1090.0, 27.5))


def stalled_car_three_lanes(traffic: Traffic):
    """A car stands in the middle of three lanes, with traffic on both sides."""
    traffic.add("stalled", traffic.script.hazard, traffic.ours + 0.2, -0.03, engine=False, hazard=True)
    lanes = (
        ("l", 0, ((28.0, 28.0), (135.0, 27.0), (-42.0, 29.0))),
        ("r", 2, ((62.0, 24.5), (185.0, 24.0), (-30.0, 25.5))),
    )
    for first, (group, lane, cars) in zip((0, 3), lanes):
        for k, (ahead, speed) in enumerate(cars):
            lateral = -traffic.road.lane_offset(lane) + traffic.wander(first + k)
            model = traffic.models(group)[k]
            traffic.add(f"{group}_{LETTERS[k]}", ahead + speed * traffic.t, lateral, model=model)
    traffic.oncoming((480.0, 27.0), (640.0, 29.0), (800.0, 25.5), (980.0, 28.0))


def lead_car_brakes(traffic: Traffic):
    """The car in front of us brakes hard to a stop."""
    begin = traffic.script.brakes_at or 8.0
    ahead, braking, standing = brake_to_stop(46.0, 25.0, traffic.script.hazard, begin, traffic.t)
    traffic.add("lead", ahead, traffic.ours + 0.1, brake=braking, hazard=standing > 1.0)
    traffic.passing((15.0, 27.0), (110.0, 26.5), (-40.0, 28.0))
    traffic.oncoming((500.0, 27.5), (610.0, 29.0), (760.0, 28.0), (890.0, 27.0), (1030.0, 29.5))


def car_cuts_in(traffic: Traffic):
    """A faster car passes us, moves into our lane and brakes to a stop."""
    t = traffic.t
    ahead, braking, _ = brake_to_stop(22.0, 28.5, traffic.script.hazard, traffic.script.brakes_at or 7.5, t)
    u = min(max((t - 4.0) / 2.5, 0.0), 1.0)
    sideways = traffic.ours - traffic.left
    angle = math.atan2(sideways * 6.0 * u * (1.0 - u) / 2.5, 28.5)
    lateral = traffic.left + sideways * smoothstep(u)
    traffic.add("cutter", ahead, lateral, angle, brake=braking, hazard=braking and t > 17.0)
    traffic.add("ahead", 160.0 + 24.0 * t, traffic.ours + traffic.wander(1))
    for k, (ahead, speed) in enumerate(((-45.0, 27.0), (140.0, 26.5))):
        lateral = traffic.left + traffic.wander(k + 2)
        traffic.add(f"left_{LETTERS[k]}", ahead + speed * t, lateral, model=traffic.models("left")[k])
    traffic.oncoming((540.0, 27.0), (700.0, 29.0), (860.0, 28.0), (1010.0, 27.5))


def standing_queue(traffic: Traffic):
    """Cars stand in both lanes, and three more brake behind them."""
    stop, t = traffic.script.hazard, traffic.t
    queue = (
        ("jam_e2", traffic.ours, ((9.0, 0.10), (16.8, -0.18), (25.0, 0.05))),
        ("jam_e1", traffic.left, ((12.5, -0.12), (20.6, 0.15))),
    )
    for group, lane, cars in queue:
        for k, (behind_stop, offset) in enumerate(cars):
            model = traffic.models(group)[k]
            traffic.add(f"{group}_{k}", stop + behind_stop, lane + offset, model=model, brake=True, hazard=k == 0)
    left_a, left_b = traffic.models("left")
    arriving = (
        ("lead", None, 52.0, 25.0, stop, 4.0, traffic.ours + 0.05),
        ("left_a", left_a, 18.0, 25.5, stop + 3.5, 3.4, traffic.left + 0.08),
        ("left_b", left_b, -38.0, 26.0, stop - 5.0, 3.2, traffic.left - 0.1),
    )
    for role, model, ahead, speed, end, deceleration, lateral in arriving:
        begin = braking_begin(ahead, speed, end, deceleration)
        ahead, braking, _ = brake_to_stop(ahead, speed, end, begin, t)
        traffic.add(role, ahead, lateral, model=model, brake=braking)
    traffic.oncoming((560.0, 27.0), (760.0, 28.5), (950.0, 27.5))


def slowing_convoy(traffic: Traffic):
    """Both lanes slow down inside the smoke but keep moving."""
    zone = (150.0, 265.0)
    for k, (role, ahead) in enumerate((("lead", 42.0), ("ahead_a", 104.0), ("ahead_b", 171.0))):
        ahead, slowing = slow_down(ahead, 25.0, 15.3, zone, traffic.t)
        traffic.add(role, ahead, traffic.ours + traffic.wander(k), brake=slowing)
    for k, ahead in enumerate((-34.0, 66.0, 139.0)):
        ahead, slowing = slow_down(ahead, 26.0, 16.0, zone, traffic.t)
        lateral = traffic.left + traffic.wander(k + 3)
        traffic.add(f"left_{LETTERS[k]}", ahead, lateral, model=traffic.models("left")[k], brake=slowing)
    traffic.oncoming((520.0, 27.0), (690.0, 28.5), (840.0, 27.5), (1010.0, 29.0))


def slow_car(traffic: Traffic):
    """A very slow car with hazard lights is in our lane."""
    t = traffic.t
    traffic.add("slow", 150.0 + 9.2 * t, traffic.ours + 0.15 + traffic.wander(0), hazard=True)
    for k, (ahead, speed) in enumerate(((95.0, 26.5), (-85.0, 27.0))):
        lateral = traffic.left + traffic.wander(k + 1)
        traffic.add(f"left_{LETTERS[k]}", ahead + speed * t, lateral, model=traffic.models("left")[k])
    traffic.oncoming((540.0, 27.0), (720.0, 28.5), (930.0, 27.5))


def police_on_shoulder(traffic: Traffic):
    """A broken-down car and a patrol car with flashing lights stand on the right shoulder."""
    road = traffic.road
    shoulder = -(road.first_line + road.section.lanes * road.lane_width + 1.75)
    traffic.add("stalled", traffic.script.hazard, shoulder, 0.02, engine=False, hazard=True)
    traffic.add("patrol", traffic.script.hazard - 13.0, shoulder + 0.25, -0.05, red=traffic.t % 0.5 < 0.25)
    traffic.passing((60.0, 26.5), (190.0, 26.0))
    traffic.oncoming((520.0, 27.0), (700.0, 28.5), (900.0, 27.5))


def few_cars_on_slow_road(traffic: Traffic):
    """Two other cars slow down with us on a winding canyon road."""
    _two_cars_slow_down(traffic, (112.0, 17.0, 10.0), (-75.0, 18.5, 10.5), (170.0, 270.0))
    traffic.oncoming((420.0, 14.0), (610.0, 13.0), (830.0, 14.5))


def few_cars(traffic: Traffic):
    """Two other cars slow down with us. Their speeds follow from ours."""
    v = traffic.script.speed
    slow, zone = traffic.script.slow_speed, traffic.script.slow_zone
    _two_cars_slow_down(traffic, (4.2 * v, v, slow * 1.02), (-2.6 * v, v * 1.09, slow * 1.08), zone)
    traffic.oncoming((17.0 * v, 0.80 * v), (25.0 * v, 0.74 * v), (34.0 * v, 0.83 * v))


def _two_cars_slow_down(traffic: Traffic, lead: tuple, left: tuple, zone: tuple[float, float]):
    """Add a car in front of us and one in the left lane, given as (distance ahead, speed, speed after the zone)."""
    ahead, slowing = slow_down(*lead, zone, traffic.t)
    traffic.add("lead", ahead, traffic.ours + traffic.wander(0), brake=slowing)
    ahead, slowing = slow_down(*left, zone, traffic.t)
    traffic.add("left_a", ahead, traffic.left + traffic.wander(1), model=traffic.models("left")[0], brake=slowing)


# (lane, distance ahead) of the cars around us; we are in lane 1 at 0 m
DENSE_TRAFFIC = (
    *((0, ahead) for ahead in (-52.0, -9.0, 37.0, 84.0, 131.0)),
    *((1, ahead) for ahead in (38.0, 86.0, 135.0, 181.0)),
    *((2, ahead) for ahead in (-38.0, 12.0, 58.0, 107.0, 156.0)),
)


def dense_traffic(traffic: Traffic):
    """All three lanes are full, slow down and keep moving."""
    road, speed = traffic.road, traffic.script.speed
    # The red Explorer looks as if it glows in smoke, so it only appears on the other side.
    pool = [model for model in CAR_POOL if model != "explorer"]
    for i, (lane, ahead) in enumerate(DENSE_TRAFFIC):
        ahead, slowing = slow_down(ahead, speed + (1.2, 0.0, -0.8)[lane], 12.5, (120.0, 235.0), traffic.t)
        model = pool[(3 * i + 5 * lane) % len(pool)]
        traffic.add(f"e{lane}_{i}", ahead, -road.lane_offset(lane) + traffic.wander(i), model=model, brake=slowing)
    for i in range(10):
        ahead = 330.0 + 46.0 * i + 9.0 * math.sin(2.3 * i) - (13.0 + 0.6 * (i % 3)) * traffic.t
        lateral = road.lane_offset(i % 3) + traffic.wander(i + 20)
        traffic.add(f"on_{i:02d}", ahead, lateral, FACING_US, model=_oncoming_model(5 * i + 2))


def evacuation(traffic: Traffic):
    """Our side is empty, while a long column leaves the smoke on the other side."""
    for i in range(13):
        lane = i % 2
        ahead = 190.0 + 34.0 * i + 7.0 * math.sin(1.9 * i)
        speed = 15.0 + 1.1 * (lane == 0) + 0.4 * math.sin(1.3 * i)
        lateral = traffic.road.lane_offset(lane) + traffic.wander(i)
        traffic.add(f"on_{i:02d}", ahead - speed * traffic.t, lateral, FACING_US, model=_oncoming_model(7 * i + 1))


def _oncoming_model(number: int) -> str:
    """Pick a car model for the other side of the highway."""
    pool = (*CAR_POOL, "ct5")
    return pool[number % len(pool)]
