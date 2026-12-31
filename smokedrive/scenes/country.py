"""The scenes on a country road."""

from collections.abc import Callable
from dataclasses import dataclass

from smokedrive.scenes.actors import FACING_US, ActorState, Obstacle, place
from smokedrive.scenes.base import Scene
from smokedrive.scenes.country_road import CountryRoad
from smokedrive.scenes.road import Road

FINISH_AFTER = 15.0
RIGHT_LANE, MIDDLE = -1.8, 0.0


@dataclass(frozen=True)
class CountryScript:
    """One scene. All distances are metres from where our car starts.

    title         one line that says what happens
    number        the number in data/scenes.csv
    road          its road
    light         one of light.LIGHTS
    speed         our starting speed in m/s
    hazard        where the event of the scene begins and ends
    front         where the smoke of the "50m_wall" level begins
    density       the smoke of the fixed levels has to be this much thicker to give their visibility
    signs         where the two warning signs stand
    obstacles     function that lists the things on the road
    traffic       function that lists the other cars at a given time
    smoke_colour  colour of the smoke
    visibility    in the scene's own smoke, in metres
    """

    title: str
    number: int
    road: CountryRoad
    light: str
    speed: float
    hazard: tuple[float, float]
    front: float
    density: float
    signs: tuple[float, float]
    obstacles: Callable[[Road], list[Obstacle]]
    traffic: Callable[[Road, float], list[ActorState]] = lambda road, t: []
    smoke_colour: str = "amber"
    visibility: float = 50.0  # in the scenes' own smoke


def _on_road(road: Road, name: str, kind: str, s: float, lateral: float, length: float, width: float) -> Obstacle:
    """Put a thing on the road."""
    x, y, _, heading = (float(v) for v in road.pose(s, lateral))
    return Obstacle(name, kind, x, y, heading, length, width)


def _cones(road: Road) -> list[Obstacle]:
    """Eleven cones that close our lane, from the right edge to the middle."""
    return [_on_road(road, f"cone{k}", "cone", 80.0 + 6.0 * k, -3.3 + 0.31 * k, 0.5, 0.5) for k in range(11)]


def _rocks(road: Road) -> list[Obstacle]:
    """Three rocks that have fallen onto our lane."""
    rocks = ((0.0, -1.8, 1.1), (1.4, -0.4, 0.7), (2.0, -2.9, 0.6))
    return [
        _on_road(road, f"rock{k}", "rock", 120.0 + ahead, lateral, 2 * radius, 1.64 * radius)
        for k, (ahead, lateral, radius) in enumerate(rocks)
    ]


def _bridge_rails(road: CountryRoad) -> list[Obstacle]:
    """The railings of the narrow bridge."""
    start, end = road.bridge
    middle, length = (start + end) / 2, end - start
    return [
        _on_road(road, f"{side}_railing", "railing", middle, lateral, length, 0.3)
        for side, lateral in (("left", 2.35), ("right", -2.35))
    ]


def _pilot_car_and_queue(road: Road, t: float) -> list[ActorState]:
    """A pilot car leads us over the bridge. Two cars wait on the other side until we have passed."""
    braking = min(max(t - 26.0, 0.0), 2.0)
    pilot = 22.0 + 5.0 * min(t, 26.0) + 5.0 * braking - 1.25 * braking**2
    return [
        place(road, "pilot", "pilot_car", pilot, MIDDLE),
        place(road, "opposing_1", "grey_car", 170.0, MIDDLE, FACING_US),
        place(road, "opposing_2", "white_car", 178.0, MIDDLE, FACING_US),
    ]


SCENES = {
    "049_work_zone_merge": CountryScript(
        "Cones close our lane at a work zone",
        number=49,
        road=CountryRoad(number=49, end=1000.0, lane_centre=RIGHT_LANE),
        light="country_low_sun",
        speed=10.0,
        hazard=(80.0, 140.0),
        front=60.0,
        density=2.0,
        signs=(35.0, 65.0),
        obstacles=_cones,
    ),
    "050_rockfall_crest": CountryScript(
        "Rocks on our lane, in a bend behind a low crest",
        number=50,
        road=CountryRoad(number=50, end=640.0, lane_centre=RIGHT_LANE, bend=300.0),
        light="country_noon",
        speed=10.0,
        hazard=(120.0, 123.0),
        front=45.0,
        density=1.65,
        signs=(45.0, 80.0),
        obstacles=_rocks,
    ),
    "051_pilot_car_bridge": CountryScript(
        "Behind a pilot car over a narrow bridge, with cars waiting on the other side",
        number=51,
        road=CountryRoad(number=51, end=1000.0, lane_centre=MIDDLE, bridge=(80.0, 130.0)),
        light="country_noon",
        speed=5.0,
        hazard=(80.0, 130.0),
        front=45.0,
        density=1.7,
        signs=(35.0, 65.0),
        obstacles=_bridge_rails,
        traffic=_pilot_car_and_queue,
    ),
}


class CountryScene(Scene):
    """One scene on the country road."""

    family = "country"
    night = False
    ego_start = 0.0
    on_road = (-4.8, 4.8)  # with the gravel beside the asphalt
    give_up = (-8.0, 8.0)

    def __init__(self, name: str):
        """Set up a scene."""
        self.name = name
        self.script = script = SCENES[name]
        self.road = script.road
        self.start_speed = script.speed
        self.hazard_s = script.hazard[0]
        self.finish_s = script.hazard[1] + FINISH_AFTER
        self.obstacles = tuple(script.obstacles(self.road))

    def actors(self, t: float) -> list[ActorState]:
        """List all road users at a given time."""
        return self.script.traffic(self.road, t)

    def smoke_visibility(self, visibility: float, fixed_level: bool) -> float:
        """Get the visibility to ask for, so that the smoke of a fixed level really has the visibility of its name."""
        return visibility / (self.script.density if fixed_level else 1.0)


def load(name: str, condition: str = "clear") -> CountryScene:
    """Create one of the scenes."""
    return CountryScene(name)
