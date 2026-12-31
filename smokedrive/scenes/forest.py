"""The scenes on the rainy forest highway."""

import math

from smokedrive.scenes.actors import FACING_US, PERSON, ActorState, braking_to
from smokedrive.scenes.base import RoadsideRail
from smokedrive.scenes.rain import Moment, RainScene
from smokedrive.scenes.rain_road import ForestRoad
from smokedrive.scenes.timing import smoothstep
from smokedrive.scenes.weather_scene import WeatherScript

SPEED = 18.0  # m/s, about 40 mph
APPROACH = 150.0  # metres that we drive before the start of the scene
RAIL_OFFSET, RAIL_THICKNESS = -6.0, 0.10


def _emergency_stop(now: Moment) -> list[ActorState]:
    """A fire engine stands across our lane, a car waits on the shoulder behind it."""
    lane, hazard = now.scene.road.lane_centre, now.scene.script.hazard
    others = [
        now.put("engine", "fire_engine", hazard + 3.0, lane - 0.35, 0.22, now.emergency),
        now.put("sh_r", "explorer", hazard + 19.0, -4.7, 0.0, now.stranded),
        now.put("ped", PERSON, hazard - 3.5, lane - 2.3, math.pi / 2),
    ]
    for k, (role, model) in enumerate((("o0", "mazda3"), ("o1", "c300"))):
        s = hazard + 14.0 * (now.arrival - 1.0 + 4.5 * k - now.t)
        others.append(now.put(role, model, s, -lane, FACING_US, now.driving))
    return others


def _lead_brakes(now: Moment) -> list[ActorState]:
    """The car ahead of us brakes hard behind cars that already stand."""
    scene = now.scene
    lane, hazard = scene.road.lane_centre, scene.script.hazard
    # 32 m ahead of us at the start and at our speed, it stops 7.5 m behind the queue
    since_start = now.t + scene.approach / scene.start_speed
    s, braking = braking_to(32.0 - scene.approach, scene.start_speed, since_start, hazard + 0.5, 4.5)
    return [
        now.put("stalled", "jeep", hazard + 8.0, lane, 0.0, now.lamps(brake=True)),
        now.put("q2", "escalade", hazard + 15.5, lane + 0.1, 0.0, now.lamps(brake=True)),
        now.put("q1", "evoque", s, lane, 0.0, now.lamps(brake=braking)),
        now.put("o0", "mazda3", hazard + 15.0 * (now.arrival + 2.0 - now.t), -lane, FACING_US, now.driving),
    ]


def _oncoming_drift(now: Moment) -> list[ActorState]:
    """An oncoming car drifts over the centre line, 1.3 m into our lane, and gets back."""
    lane, hazard = now.scene.road.lane_centre, now.scene.script.hazard
    late = now.t - now.arrival
    s = hazard - 17.0 * late
    drift = smoothstep((late + 5.0) / 2.4) - smoothstep((late + 2.0) / 2.4)
    swing = smoothstep((late + 5.0) / 1.2) - smoothstep((late + 3.8) / 1.2)
    back = smoothstep((late + 2.0) / 1.2) - smoothstep((late + 0.8) / 1.2)
    facing = FACING_US + 0.06 * swing - 0.06 * back
    return [
        now.put("o0", "mazda3", s, -lane - 2.2 * drift, facing, now.driving),
        now.put("o1", "c300", s + 70.0, -lane, FACING_US, now.driving),
    ]


def _person_at_breakdown(now: Moment) -> list[ActorState]:
    """Somebody steps from a car on the shoulder into our lane."""
    lane, hazard = now.scene.road.lane_centre, now.scene.script.hazard
    step = smoothstep((now.t - (now.arrival - 4.6)) / 3.2)
    return [
        now.put("sh_r", "explorer", hazard + 4.0, -4.75, 0.0, now.stranded),
        now.put("ped", PERSON, hazard, -3.95 + 1.75 * step, math.pi / 2),
        now.put("o0", "mazda3", hazard + 15.0 * (now.arrival + 3.0 - now.t), -lane, FACING_US, now.driving),
    ]


def _stalled_on_curve(now: Moment) -> list[ActorState]:
    """A car stands in our lane inside a right bend while two others come the other way."""
    lane, hazard = now.scene.road.lane_centre, now.scene.script.hazard
    s = hazard + 16.0 * (now.arrival + 1.5 - now.t)
    return [
        now.put("stalled", "jeep", hazard, lane + 0.15, 0.05, now.stranded),
        now.put("o0", "mazda3", s, -lane, FACING_US, now.driving),
        now.put("o1", "c300", s + 95.0, -lane, FACING_US, now.driving),
    ]


SCENES = {
    "081_emergency_stop": WeatherScript(
        title="Fire engine across our lane, oncoming traffic",
        start=1910.0,
        hazard=140.0,
        actors=_emergency_stop,
    ),
    "082_lead_brakes_hard": WeatherScript(
        title="Car ahead brakes hard for standing cars",
        start=2600.0,
        hazard=140.0,
        actors=_lead_brakes,
    ),
    "083_oncoming_drift": WeatherScript(
        title="Oncoming car drifts over the centre line in a left bend",
        start=1560.0,
        hazard=140.0,
        actors=_oncoming_drift,
    ),
    "084_person_at_breakdown": WeatherScript(
        title="Person steps into our lane from a broken-down car",
        start=1260.0,
        hazard=140.0,
        actors=_person_at_breakdown,
    ),
    "085_stalled_car_on_curve": WeatherScript(
        title="Stalled car in a right bend",
        start=860.0,
        hazard=140.0,
        actors=_stalled_on_curve,
    ),
}


def load(name: str, condition: str) -> RainScene:
    """Load a scene of the forest highway."""
    road = ForestRoad()
    scene = RainScene(name, SCENES[name], road, condition, "forest", SPEED, APPROACH, give_up=9.0)
    scene.rails = (RoadsideRail("guardrail", RAIL_OFFSET, RAIL_THICKNESS, road.rail_right),)
    return scene
