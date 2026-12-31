"""The scenes on the snowy mountain pass."""

import math

from smokedrive.scenes.actors import FACING_US, PERSON, Track, parked
from smokedrive.scenes.base import RoadsideRail
from smokedrive.scenes.snow import SnowScene
from smokedrive.scenes.snow_road import AlpineRoad
from smokedrive.scenes.weather_scene import WeatherScript

GUARDRAIL_OFFSET = 4.92  # its front face, from the centre line

SCENES = {
    "090_stalled_car_past_bend": WeatherScript(
        title="Car slid to a stop inside a left bend",
        start=560.0,
        hazard=130.0,
        actors=(parked("stalled", "jeep", 150, -0.5, angle=0.30, lights=("hazard",)),),
    ),
    "091_stranded_motorist": WeatherScript(
        title="Car stuck in the snow bank, its driver walks into the lane",
        start=1000.0,
        hazard=121.0,
        actors=(
            parked("stalled", "jeep", 152, -1.20, angle=-0.10, lights=("hazard",)),
            Track(
                "ped",
                PERSON,
                ((0, 141, -1.12), (5, 141, -1.12), (11, 141, -0.42), (16, 141, -0.42)),
                angle=math.pi / 2,
            ),
        ),
    ),
    "092_oncoming_slide": WeatherScript(
        title="Oncoming car slides over the centre line in a downhill bend",
        start=1750.0,
        hazard=185.0,
        actors=(
            Track(
                "o0",
                "range_rover",
                ((0, 300, 0.5), (4, 252, 0.5), (6, 228, -0.30), (8.5, 198, -0.30), (10.5, 174, 0.5), (24, 12, 0.5)),
                facing=FACING_US,
                lights=("head",),
            ),
        ),
    ),
    "093_fire_engine_at_crest": WeatherScript(
        title="Fire engine and a car in the snow bank near a crest",
        start=1480.0,
        hazard=135.0,
        actors=(
            parked("engine", "fire_engine", 155, -0.5, lights=("red",)),
            parked("stalled", "jeep", 171, -1.12, angle=0.45, lights=("hazard",)),
        ),
    ),
}


def load(name: str, condition: str) -> SnowScene:
    """Create one of the scenes."""
    road = AlpineRoad()
    scene = SnowScene(name, SCENES[name], road, speed=15.0, give_up=7.5, condition=condition)
    scene.rails = (RoadsideRail("guardrail", -GUARDRAIL_OFFSET, 0.10, road.rail_right),)
    return scene
