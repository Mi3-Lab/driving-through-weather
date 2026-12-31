"""The scenes on the farm road."""

import math

from smokedrive.scenes.actors import PERSON, blinking
from smokedrive.scenes.open_country import OpenScene, red_beacon
from smokedrive.scenes.open_country_road import ValleyRoad
from smokedrive.scenes.timing import smoothstep
from smokedrive.scenes.weather_scene import WeatherScript

SPEED, APPROACH = 20.1168, 120.0  # 45 mph
EGO, OTHER = -ValleyRoad.lane_width / 2, ValleyRoad.lane_width / 2  # our lane and the oncoming one
ON_ROAD = (-ValleyRoad.paved, ValleyRoad.paved)
GIVE_UP = (-7.5, 7.5)


def _stalled(scene: OpenScene, tau: float) -> list:
    """A stalled car in our lane, while oncoming cars close the gap to pass it."""
    stop = 150.0
    return [
        scene.put("stalled", "jeep", stop, EGO + 0.15, 0.02, hazard=blinking(tau)),
        scene.put("o0", "ct5", stop + 70.0 - 18.0 * (tau - 7.46), OTHER, math.pi, **scene.running),
        scene.put("o1", "explorer", stop + 330.0 - 19.0 * (tau - 7.46), OTHER, math.pi, **scene.running),
    ]


def _person(scene: OpenScene, tau: float) -> list:
    """A person in our lane beside an unlit car on the shoulder."""
    stop = 140.0
    return [
        scene.put("ped", PERSON, stop, EGO - 0.75, math.pi / 2),
        scene.put("truck", "escalade", stop + 7.0, EGO - 3.1, 0.03, hazard=False),
        scene.put("o0", "ct5", stop + 420.0 - 18.0 * tau, OTHER, math.pi, **scene.running),
    ]


def _head_on(scene: OpenScene, tau: float) -> list:
    """An oncoming car overtakes a slow one in our lane and returns late."""
    out = min(1.0, max(0.0, (tau - 3.5) / 1.8))
    back = min(1.0, max(0.0, (tau - 7.2) / 1.6))
    ours = smoothstep(out) * (1 - smoothstep(back))  # how far it has moved into our lane
    nose = math.pi + 0.10 * math.sin(math.pi * out) - 0.10 * math.sin(math.pi * back)
    return [
        scene.put("slow", "tahoe", 393.5 - 11.0 * tau, OTHER, math.pi, **scene.running),
        scene.put("ot", "c200", 470.0 - 24.0 * tau, OTHER + (EGO - OTHER) * ours, nose, head=True, tail=scene.lamps_on),
    ]


def _slow_vehicle(scene: OpenScene, tau: float) -> list:
    """A very slow car ahead with hazard lights, and a row of oncoming cars."""
    return [
        scene.put("slow", "tahoe", 110.0 + 4.0 * tau, EGO, hazard=blinking(tau), tail=scene.lamps_on),
        scene.put("o0", "ct5", 330.0 - 18.0 * tau, OTHER, math.pi, **scene.running),
        scene.put("o1", "explorer", 470.0 - 18.5 * tau, OTHER, math.pi, **scene.running),
        scene.put("o2", "c300", 640.0 - 18.0 * tau, OTHER, math.pi, **scene.running),
    ]


def _fire_engine(scene: OpenScene, tau: float) -> list:
    """A fire engine across our lane, a firefighter on foot and an SUV on the shoulder."""
    blink, stop = blinking(tau), 170.0
    return [
        scene.put("engine", "fire_engine", stop, EGO + 0.5, 0.55, red=red_beacon(tau), hazard=blink),
        scene.put("ped", PERSON, stop - 11.0, EGO + 0.7, math.pi / 2),
        scene.put("pol", "range_rover", stop - 24.0, EGO - 3.0, hazard=blink),
    ]


SCENES = {
    "102_stalled_car": WeatherScript("Stalled car, oncoming traffic", start=450.0, hazard=150.0, actors=_stalled),
    "103_person_in_lane": WeatherScript(
        "Person in our lane beside an unlit car", start=450.0, hazard=140.0, actors=_person
    ),
    "104_head_on": WeatherScript("Oncoming car overtakes in our lane", start=1150.0, hazard=200.0, actors=_head_on),
    "105_slow_vehicle": WeatherScript(
        "Slow vehicle ahead, oncoming traffic", start=450.0, hazard=150.0, actors=_slow_vehicle
    ),
    "106_fire_engine_across_lane": WeatherScript(
        "Fire engine across our lane", start=1150.0, hazard=170.0, actors=_fire_engine
    ),
}


def load(name: str, condition: str) -> OpenScene:
    """Create one of the scenes."""
    return OpenScene(name, SCENES[name], ValleyRoad(), condition, SPEED, APPROACH, ON_ROAD, GIVE_UP)
