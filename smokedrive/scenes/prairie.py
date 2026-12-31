"""The scenes on the snowy highway through farmland."""

import math

from smokedrive.scenes.actors import FACING_US, PERSON, Track, parked
from smokedrive.scenes.snow import SnowScene
from smokedrive.scenes.snow_road import PrairieRoad
from smokedrive.scenes.weather_scene import WeatherScript

SCENES = {
    "094_stalled_car_oncoming": WeatherScript(
        title="Stalled car, oncoming car passes it",
        start=400.0,
        hazard=130.0,
        actors=(
            parked("stalled", "jeep", 150, -0.5, lights=("hazard",)),
            Track("o0", "range_rover", ((0, 240, 0.5), (24, 75, 0.5)), facing=FACING_US, lights=("head",)),
        ),
    ),
    "095_person_crossing": WeatherScript(
        title="Person crosses both lanes from a parked car",
        start=900.0,
        hazard=130.0,
        actors=(
            parked("stalled", "jeep", 140, -1.32, lights=("hazard",)),
            Track("ped", PERSON, ((0, 150, -1.15), (3, 150, -1.15), (13, 150, 0.8), (16, 150, 0.8)), angle=math.pi / 2),
        ),
    ),
    "096_wrong_way_car": WeatherScript(
        title="Car comes at us in our lane and stops",
        start=1450.0,
        hazard=190.0,
        actors=(
            Track(
                "o0",
                "range_rover",
                ((0, 250, -0.5), (5, 215, -0.5), (9, 200, -0.5), (16, 200, -0.5)),
                facing=FACING_US,
                lights=("head",),
            ),
        ),
    ),
    "097_queue_behind_fire_engine": WeatherScript(
        title="Car queued behind a fire engine in our lane",
        start=2200.0,
        hazard=123.0,
        actors=(
            parked("engine", "fire_engine", 158, -0.5, lights=("red",)),
            parked("q1", "range_rover", 143, -0.5, lights=("tail", "brake")),
        ),
    ),
}


def load(name: str, condition: str) -> SnowScene:
    """Create one of the scenes."""
    return SnowScene(name, SCENES[name], PrairieRoad(), speed=20.1168, give_up=11.0, condition=condition)
