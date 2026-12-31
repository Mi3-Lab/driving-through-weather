"""The scenes on the desert interstate."""

import math

from smokedrive.scenes.actors import PERSON, blinking, braking_to
from smokedrive.scenes.open_country import OpenScene, red_beacon
from smokedrive.scenes.open_country_road import DesertRoad
from smokedrive.scenes.weather_scene import WeatherScript

SPEED, APPROACH = 26.8224, 160.0  # 60 mph
EGO, PASSING = -DesertRoad.outer_lane, -DesertRoad.inner_lane  # our lane and the one to its left
ON_ROAD = (-DesertRoad.paved, -DesertRoad.median)
GIVE_UP = (-24.5, -5.2)  # 3.8 m beyond the asphalt on either side

# start along the other carriageway, lane (offset on our side of the median, mirrored) and speed
ONCOMING = (
    ("o0", "ct5", 520.0, DesertRoad.outer_lane, 29.0),
    ("o1", "explorer", 760.0, DesertRoad.inner_lane, 32.0),
    ("o2", "c300", 1010.0, DesertRoad.outer_lane, 28.0),
    ("o3", "evoque", 1330.0, DesertRoad.inner_lane, 31.0),
)


def _oncoming(scene: OpenScene, tau: float, cars: tuple = ONCOMING, further: float = 0.0) -> list:
    """Drive cars towards us on the other carriageway."""
    return [
        scene.put(role, model, s + further - v * tau, lane, math.pi, **scene.running)
        for role, model, s, lane, v in cars
    ]


def _stalled(scene: OpenScene, tau: float) -> list:
    """A stalled SUV in our lane, and two cars that pass it."""
    return [
        *_oncoming(scene, tau),
        scene.put("stalled", "jeep", 230.0, EGO + 0.25, 0.03, hazard=blinking(tau)),
        scene.put("p0", "c200", -12.0 + 31.0 * tau, PASSING, **scene.running),
        scene.put("p1", "tahoe", -95.0 + 30.0 * tau, PASSING + 0.15, **scene.running),
    ]


def _pileup(scene: OpenScene, tau: float) -> list:
    """Crashed cars across both lanes, and a car ahead of us that brakes hard."""
    blink, crash = blinking(tau), 250.0
    s, braking = braking_to(70.0, SPEED, tau, crash - 14.0, 6.0)
    return [
        *_oncoming(scene, tau),
        scene.put("stalled", "jeep", crash, EGO + 0.4, 0.36, hazard=blink, brake=True),
        scene.put("q1", "rr", crash + 8.5, PASSING - 0.3, -0.22, hazard=blink),
        scene.put("q2", "escalade", crash + 19.0, EGO - 0.2, 0.08, hazard=not blink, brake=True),
        scene.put("sh", "rrs", crash - 9.0, EGO - 3.6, -0.05, hazard=blink),
        scene.put("lead", "mazda3", s, EGO, tail=scene.lamps_on, brake=braking, hazard=braking and blink),
    ]


def _wrong_way(scene: OpenScene, tau: float) -> list:
    """A car that drives towards us in our lane, while another car passes us."""
    return [
        *_oncoming(scene, tau, ONCOMING[:2], 200.0),
        scene.put("ww", "c300", 520.0 - 24.0 * tau, EGO + 0.2, math.pi, head=True),
        scene.put("p0", "c200", 95.0 + 27.5 * tau, PASSING, **scene.running),
    ]


def _fire_engine(scene: OpenScene, tau: float) -> list:
    """A fire engine half in our lane, a firefighter at the lane edge and a broken-down car."""
    blink, scene_s = blinking(tau), 240.0
    return [
        *_oncoming(scene, tau),
        scene.put("engine", "fire_engine", scene_s, EGO - 2.45, 0.04, red=red_beacon(tau), hazard=blink),
        scene.put("ped", PERSON, scene_s - 8.0, EGO - 1.1, math.pi / 2),
        scene.put("dis", "mazda3", scene_s + 14.0, EGO - 3.6, hazard=blink),
        scene.put("p0", "c200", -30.0 + 30.0 * tau, PASSING, **scene.running),
    ]


SCENES = {
    "098_stalled_car": WeatherScript("Stalled SUV in our lane", start=700.0, hazard=230.0, actors=_stalled),
    "099_pileup": WeatherScript(
        "Pile-up across both lanes, car ahead brakes hard", start=700.0, hazard=236.0, actors=_pileup
    ),
    "100_wrong_way_car": WeatherScript("Car drives at us in our lane", start=2620.0, hazard=274.0, actors=_wrong_way),
    "101_fire_engine_at_edge": WeatherScript(
        "Fire engine and firefighter at the edge of our lane", start=2620.0, hazard=240.0, actors=_fire_engine
    ),
}


def load(name: str, condition: str) -> OpenScene:
    """Create one of the scenes."""
    return OpenScene(name, SCENES[name], DesertRoad(), condition, SPEED, APPROACH, ON_ROAD, GIVE_UP)
