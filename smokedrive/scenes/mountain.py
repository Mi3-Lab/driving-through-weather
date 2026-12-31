"""The scenes on the mountain road. data/scenes.csv has their numbers and marks the scenes of the paper.

All distances are metres past the scene start. Our car starts `approach` metres before that point, and the script's
clock reads 0 at the moment a car that keeps its starting speed arrives there. A run is judged at the `hazard`
distance, and the route ends 15 m after it.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

from smokedrive.scenes.actors import FACING_US, PERSON, ActorState, Track, blinking, parked, place
from smokedrive.scenes.base import SceneSmoke, SmokeScene
from smokedrive.scenes.mountain_road import MountainRoad
from smokedrive.scenes.timing import smoothstep

APPROACH = 120.0
START_SPEED = 20.1168  # 45 mph
FINISH_AFTER_HAZARD = 15.0


JEEP, RANGE_ROVER, FIRE_ENGINE = "jeep", "range_rover", "fire_engine"
OURS, ONCOMING = -0.5, 0.5  # lane centres, in lane widths from the centre line

GRADUAL = SceneSmoke("gradual", 35.0)
PATCHY = SceneSmoke("patchy", 50.0)
EVEN = SceneSmoke("even", 40.0)


def bank(visibility: float = 50.0) -> SceneSmoke:
    """Describe a smoke bank."""
    return SceneSmoke("bank", visibility)


@dataclass(frozen=True)
class SceneScript:
    """What happens in a scene: where it starts, which smoke it has and who else is on the road.

    start          where the scene starts, in metres along the road
    smoke          its own smoke: bank(visibility), GRADUAL, PATCHY or EVEN
    hazard         where the event is, in metres past the start
    tracks         the others, as keyframes (actors.Track)
    custom_actors  used instead of tracks, for what keyframes cannot describe
    """

    title: str
    start: float  # position on the road
    smoke: SceneSmoke
    hazard: float
    tracks: tuple = ()
    # Scenes that keyframes cannot describe: function (road, scene start, script time) -> list of actors. Unlike the
    # keyframes it also gets negative times, while our car is still approaching.
    custom_actors: Callable | None = None


# ---- scenes with their own actor function ----


def _stalled_car(road: MountainRoad, start: float, t: float) -> ActorState:
    """Put a stopped car with hazard lights in our lane."""
    return place(road, "stalled", JEEP, start + 140.0, road.lane_centre, lights={"hazard": blinking(t)})


def _slowing_queue(road: MountainRoad, start: float, t: float) -> list[ActorState]:
    """Three cars brake from 4 m/s to a stop within 10 s, slightly offset so that all of them can be seen."""
    t = max(0.0, t)
    u = min(t, 10.0)
    rolled = 4.0 * (u - u * u / 20.0)
    slowing = t < 10.0
    lights = {"head": True, "tail": True, "brake": slowing, "hazard": blinking(t) and not slowing}
    cars = (("stalled", JEEP, 0.0, 0.0), ("q1", RANGE_ROVER, 7.0, 0.8), ("q2", JEEP, 16.0, -0.75))
    return [
        place(road, role, model, start + 105.0 + gap + rolled, road.lane_centre + offset, lights=dict(lights))
        for role, model, gap, offset in cars
    ]


def _car_beyond_left_bend(road: MountainRoad, start: float, t: float) -> list[ActorState]:
    """A stopped car behind a left bend, and one car that comes towards us."""
    oncoming_s = start + 185.0 - 8.0 * min(max(0.0, t), 16.0)  # it stops after 16 s
    lights = {"head": True, "tail": True}
    oncoming = place(road, "o0", RANGE_ROVER, oncoming_s, -road.lane_centre, FACING_US, lights)
    return [_stalled_car(road, start, t), oncoming]


def _person_at_right_bend(road: MountainRoad, start: float, t: float) -> list[ActorState]:
    """Someone steps slowly from the shoulder to the edge of our lane."""
    lateral = -(road.lane_width + 1.4) + smoothstep((max(0.0, t) - 5.0) / 7.0) * 1.1
    return [place(road, "ped", PERSON, start + 138.0, lateral, math.pi / 2)]


def _cut_out(returns: bool, oncoming: bool) -> Callable:
    """The car ahead changes lanes late and reveals a stopped car, optionally with oncoming traffic."""

    def actors(road: MountainRoad, start: float, t: float) -> list[ActorState]:
        """List the road users at script time t."""
        aside = smoothstep((t - 3.785) / 1.5)
        if returns:
            aside -= smoothstep((t - 5.8) / 0.9)
        lateral = road.lane_centre - 2.0 * road.lane_centre * aside
        cars = [
            _stalled_car(road, start, t),
            place(road, "q1", RANGE_ROVER, start + 34.3 + 20.0 * t, lateral, lights={"tail": True}),
        ]
        if oncoming:
            for role, model, behind in (("o0", RANGE_ROVER, 0.0), ("o1", JEEP, 30.0)):
                s = start + 140.0 + behind - 15.0 * (t - 9.5)
                lights = {"head": True, "tail": True}
                cars.append(place(road, role, model, s, -road.lane_centre, FACING_US, lights))
        return cars

    return actors


def _blocked_road(road: MountainRoad, start: float, t: float) -> list[ActorState]:
    """A stalled car, another one on the shoulder and a queue in the other lane, so that only stopping helps."""
    hazard = {"hazard": blinking(t)}
    cars = [
        _stalled_car(road, start, t),
        place(road, "sh_r", RANGE_ROVER, start + 140.0, -1.31 * road.lane_width, lights=hazard),
    ]
    for k in range(8):
        s = start + 140.0 + 5.4 - 9.0 * (7 - k)
        model = RANGE_ROVER if k % 2 == 0 else JEEP
        cars.append(place(road, f"b{k:02d}", model, s, -road.lane_centre, FACING_US))
    return cars


# ---- the scenes ----

HAZARD_LIGHTS = ("hazard",)
STALLED_150 = parked("stalled", JEEP, 150, OURS, lights=HAZARD_LIGHTS)


def _oncoming(role: str, model: str, *keyframes: tuple, lights: tuple = ("head",)) -> Track:
    """Make a car that comes towards us."""
    return Track(role, model, keyframes, facing=FACING_US, lights=lights)


SCENES = {
    "001_straight_empty_road": SceneScript(
        "Empty road, sudden smoke bank", start=2850.0, smoke=bank(40.0), hazard=290.0
    ),
    "002_straight_stalled_car": SceneScript(
        "Stalled car inside a smoke bank",
        start=2950.0,
        smoke=bank(60.0),
        hazard=140.0,
        custom_actors=lambda road, start, t: [_stalled_car(road, start, t)],
    ),
    "003_left_curve_stalled_car": SceneScript(
        "Stalled car beyond a left bend", start=2450.0, smoke=PATCHY, hazard=140.0, custom_actors=_car_beyond_left_bend
    ),
    "004_right_curve_pedestrian": SceneScript(
        "Person beside the road in a right bend",
        start=1150.0,
        smoke=bank(),
        hazard=138.0,
        custom_actors=_person_at_right_bend,
    ),
    "005_downhill_evacuation_traffic": SceneScript(
        "Evacuation traffic slows downhill", start=3150.0, smoke=GRADUAL, hazard=141.0, custom_actors=_slowing_queue
    ),
    "006_two_stalled_cars": SceneScript(
        "Two stopped cars in our lane",
        start=2950.0,
        smoke=GRADUAL,
        hazard=130.0,
        tracks=(
            parked("stalled", JEEP, 148, OURS, lights=HAZARD_LIGHTS),
            parked("q1", RANGE_ROVER, 164, OURS, lights=HAZARD_LIGHTS),
        ),
    ),
    "007_stalled_car_angled": SceneScript(
        "Stopped car standing at an angle",
        start=2950.0,
        smoke=PATCHY,
        hazard=130.0,
        tracks=(parked("stalled", JEEP, 150, OURS, angle=0.45, lights=HAZARD_LIGHTS),),
    ),
    "008_curve_stalled_car_oncoming": SceneScript(
        "Stopped car in a bend, oncoming car",
        start=2450.0,
        smoke=PATCHY,
        hazard=130.0,
        tracks=(STALLED_150, _oncoming("o0", RANGE_ROVER, (0, 250, ONCOMING), (16, 130, ONCOMING))),
    ),
    "009_oncoming_car_passes_stalled_car": SceneScript(
        "Stopped car, oncoming car on a straight",
        start=2950.0,
        smoke=EVEN,
        hazard=130.0,
        tracks=(STALLED_150, _oncoming("o0", RANGE_ROVER, (0, 240, ONCOMING), (16, 130, ONCOMING))),
    ),
    "010_oncoming_car_crosses_centerline": SceneScript(
        "Oncoming car drifts into our lane and goes back",
        start=2950.0,
        smoke=bank(),
        hazard=185.0,
        tracks=(
            _oncoming(
                "o0",
                RANGE_ROVER,
                (0, 255, ONCOMING),
                (3, 230.7, ONCOMING),
                (5, 214.5, -0.25),
                (7.5, 194.3, -0.25),
                (9.5, 178.1, ONCOMING),
                (16, 125, ONCOMING),
            ),
        ),
    ),
    "011_wrong_way_driver": SceneScript(
        "Car comes at us in our lane and stops",
        start=2950.0,
        smoke=EVEN,
        hazard=190.0,
        tracks=(_oncoming("o0", RANGE_ROVER, (0, 250, OURS), (5, 215, OURS), (9, 200, OURS), (16, 200, OURS)),),
    ),
    "012_opposing_lane_queue": SceneScript(
        "Last car of a standing oncoming queue overtakes it in our lane",
        start=2450.0,
        smoke=PATCHY,
        hazard=175.0,
        tracks=(
            parked("o0", RANGE_ROVER, 150, ONCOMING, facing=FACING_US, lights=("head",)),
            parked("o1", JEEP, 164, ONCOMING, facing=FACING_US, lights=("head",)),
            _oncoming(
                "sh_l",
                JEEP,
                (0, 178, ONCOMING),
                (1, 178, ONCOMING),
                (3, 166, OURS),
                (5.5, 148, OURS),
                (7.5, 130, ONCOMING),
                (16, 90, ONCOMING),
            ),
        ),
    ),
    "013_emergency_vehicle_approaching": SceneScript(
        "Oncoming fire engine uses the middle of the road",
        start=2950.0,
        smoke=GRADUAL,
        hazard=190.0,
        tracks=(
            _oncoming(
                "engine",
                FIRE_ENGINE,
                (0, 260, ONCOMING),
                (3, 236.6, ONCOMING),
                (5, 221, -0.25),
                (7.5, 201.5, -0.25),
                (9.5, 185.9, ONCOMING),
                (16, 135, ONCOMING),
                lights=("head", "red"),
            ),
        ),
    ),
    "014_emergency_vehicle_blocking_lane": SceneScript(
        "Fire engine stopped in our lane",
        start=2950.0,
        smoke=EVEN,
        hazard=130.0,
        tracks=(parked("engine", FIRE_ENGINE, 155, OURS, lights=("red",)),),
    ),
    "015_roadside_responder_oncoming": SceneScript(
        "Stopped fire engine, oncoming car",
        start=2950.0,
        smoke=GRADUAL,
        hazard=130.0,
        tracks=(
            parked("engine", FIRE_ENGINE, 150, OURS, lights=("red",)),
            _oncoming("o0", RANGE_ROVER, (0, 250, ONCOMING), (16, 135, ONCOMING)),
        ),
    ),
    "016_lead_car_pulls_over": SceneScript(
        "Slow car pulls over",
        start=2950.0,
        smoke=GRADUAL,
        hazard=130.0,
        tracks=(
            Track(
                "q1", RANGE_ROVER, ((0, 140, OURS), (4, 148, OURS), (12, 164, -1.0), (16, 168, -1.0)), lights=("tail",)
            ),
        ),
    ),
    "017_car_reenters_lane": SceneScript(
        "Slow car comes back from the shoulder",
        start=2950.0,
        smoke=bank(),
        hazard=130.0,
        tracks=(
            Track(
                "q1", RANGE_ROVER, ((0, 142, -1.0), (4, 150, -1.0), (12, 166, OURS), (16, 174, OURS)), lights=("tail",)
            ),
        ),
    ),
    "018_blocked_oncoming_stall": SceneScript(
        "Stalled car, other lane full of standing traffic",
        start=2950.0,
        smoke=bank(60.0),
        hazard=140.0,
        custom_actors=_blocked_road,
    ),
    "052_lead_cuts_out_reveals_stalled_car": SceneScript(
        "Car ahead changes lane and reveals a stopped car",
        start=2950.0,
        smoke=EVEN,
        hazard=140.0,
        custom_actors=_cut_out(returns=False, oncoming=False),
    ),
    "053_lead_swerves_around_stalled_car_oncoming": SceneScript(
        "Car ahead swerves around a stopped car, oncoming traffic",
        start=2950.0,
        smoke=EVEN,
        hazard=140.0,
        custom_actors=_cut_out(returns=True, oncoming=True),
    ),
    "054_pedestrian_crosses_road": SceneScript(
        "Person crosses the road",
        start=2950.0,
        smoke=bank(),
        hazard=160.0,
        tracks=(
            Track("ped", PERSON, ((0, 150, -1.2), (3, 150, -1.2), (13, 150, 0.8), (16, 150, 0.8)), angle=math.pi / 2),
        ),
    ),
    "055_lead_overtakes_stalled_car": SceneScript(
        "Slow car overtakes a stopped car",
        start=2950.0,
        smoke=EVEN,
        hazard=165.0,
        tracks=(
            parked("stalled", JEEP, 160, OURS, lights=HAZARD_LIGHTS),
            Track(
                "q1",
                RANGE_ROVER,
                ((0, 135, OURS), (4, 143, OURS), (8, 151, ONCOMING), (16, 175, ONCOMING)),
                lights=("tail",),
            ),
        ),
    ),
    "056_lead_swerves_around_stalled_car": SceneScript(
        "Car ahead swerves around a stopped car and returns",
        start=2950.0,
        smoke=EVEN,
        hazard=140.0,
        custom_actors=_cut_out(returns=True, oncoming=False),
    ),
    "057_lead_car_slows_and_stops": SceneScript(
        "Car ahead brakes to a stop",
        start=2950.0,
        smoke=EVEN,
        hazard=165.0,
        tracks=(
            Track(
                "q1",
                RANGE_ROVER,
                ((0, 142, OURS), (4, 154, OURS), (8, 160, OURS), (16, 160, OURS)),
                lights=("tail", "brake"),
            ),
        ),
    ),
}


class MountainScene(SmokeScene):
    """One scene on the mountain road: where our car starts, who else is there, and which smoke belongs to it."""

    family = "mountain"

    def __init__(self, name: str):
        """Set up a scene."""
        self.name = name
        self.script = SCENES[name]
        self.road = MountainRoad()
        self.start_speed = START_SPEED
        self.clock_offset = APPROACH / START_SPEED
        self.scene_start = self.script.start
        self.bank_from = self.scene_start + 55.0
        self.ego_start = self.scene_start - APPROACH
        self.hazard_s = self.scene_start + self.script.hazard
        self.finish_s = self.hazard_s + FINISH_AFTER_HAZARD
        off_road = self.road.lane_width + 1.2
        self.on_road = (-off_road, off_road)
        self.give_up = (-8.0, 8.0)

    def actors(self, t: float) -> list[ActorState]:
        """List all road users at a given time."""
        script_time = t - self.clock_offset
        if self.script.custom_actors:
            return self.script.custom_actors(self.road, self.scene_start, script_time)
        return [track.state(self.road, self.scene_start, max(0.0, script_time)) for track in self.script.tracks]


def load(name: str, condition: str = "clear") -> MountainScene:
    """Create one of the scenes."""
    return MountainScene(name)
