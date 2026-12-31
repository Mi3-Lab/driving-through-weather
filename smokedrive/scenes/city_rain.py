"""The scenes on the rainy city street."""

import math

from smokedrive.scenes.actors import FACING_US, PERSON, ActorState, braking_to
from smokedrive.scenes.rain import Moment, RainScene
from smokedrive.scenes.rain_road import LANE, CityRoad
from smokedrive.scenes.timing import smoothstep
from smokedrive.scenes.weather_scene import WeatherScript

SPEED = 15.6  # m/s, about 35 mph
APPROACH = 90.0  # metres that we drive before the start of the scene


def _oncoming_fire_engine(now: Moment) -> list[ActorState]:
    """A fire engine comes down the turn lane and the car ahead of us pulls over and stops."""
    scene = now.scene
    lane, hazard = scene.road.lane_centre, scene.script.hazard
    since_start = now.t + scene.approach / scene.start_speed
    s, braking = braking_to(34.0 - scene.approach, scene.start_speed, since_start, hazard - 22.0, 3.0)
    pull = smoothstep((s - (hazard - 60.0)) / 30.0)
    engine = hazard + 14.0 * (now.arrival - now.t)
    return [
        now.put("engine", "fire_engine", engine, -0.7, FACING_US, now.emergency),
        now.put("q1", "evoque", s, lane - 0.75 * pull, 0.0, now.lamps(brake=braking)),
        now.put("o0", "mazda3", engine + 45.0, 2 * LANE, FACING_US, now.driving),
    ]


def _person_crossing(now: Moment) -> list[ActorState]:
    """Somebody crosses from the right kerb, between cross streets."""
    scene = now.scene
    hazard = scene.script.hazard
    walk = max(0.0, now.t - (now.arrival - 3.2))
    since_start = now.t + scene.approach / scene.start_speed
    others = [
        now.put("ped", PERSON, hazard, -9.4 + min(1.5 * walk, 5.2), math.pi / 2),
        now.put("q1", "evoque", -90.0 + 46.0 + 15.0 * since_start, -LANE, 0.0, now.driving),
    ]
    for k, (role, model) in enumerate((("o0", "mazda3"), ("o1", "c300"))):
        s = hazard + 13.5 * (now.arrival - 1.5 + 4.0 * k - now.t)
        others.append(now.put(role, model, s, LANE + LANE * (k % 2), FACING_US, now.driving))
    return others


def _stalled_in_traffic(now: Moment) -> list[ActorState]:
    """A car stands in our lane while others pass it in the inner lane."""
    lane, hazard = now.scene.road.lane_centre, now.scene.script.hazard
    others = [now.put("stalled", "jeep", hazard, lane - 0.1, 0.0, now.stranded)]
    # a line of cars in the inner lane, 22 m apart; the first one passes as we get close
    for k, (role, model) in enumerate((("q1", "evoque"), ("q2", "escalade"), ("q3", "ct5"))):
        s = hazard + 14.5 * (now.t - (now.arrival - 2.2)) - 22.0 * k
        others.append(now.put(role, model, s, -LANE + 0.1 * (k % 2), 0.0, now.driving))
    for k, (role, model) in enumerate((("o0", "mazda3"), ("o1", "c300"))):
        s = hazard + 13.5 * (now.arrival - 0.5 + 3.3 * k - now.t)
        others.append(now.put(role, model, s, LANE + LANE * (k % 2), FACING_US, now.driving))
    return others


def _wrong_way_car(now: Moment) -> list[ActorState]:
    """A car comes towards us in our lane and brakes to a stop."""
    scene = now.scene
    lane, hazard = scene.road.lane_centre, scene.script.hazard
    since_start = now.t + scene.approach / scene.start_speed
    travelled, braking = braking_to(0.0, 11.0, since_start, 93.0, 3.5)
    return [
        now.put("o2", "c200", hazard + 93.0 - travelled, lane + 0.2, FACING_US, now.lamps(brake=braking)),
        now.put("q1", "evoque", -90.0 + 40.0 + 16.5 * since_start, -LANE, 0.0, now.driving),
        now.put("o0", "mazda3", hazard + 13.5 * (now.arrival + 1.0 - now.t), LANE, FACING_US, now.driving),
    ]


SCENES = {
    "086_oncoming_fire_engine": WeatherScript(
        title="Oncoming fire engine, the car ahead pulls over",
        start=1450.0,
        hazard=120.0,
        actors=_oncoming_fire_engine,
    ),
    "087_person_crossing": WeatherScript(
        title="Person crosses the street between junctions",
        start=1050.0,
        hazard=100.0,
        actors=_person_crossing,
    ),
    "088_stalled_car_in_traffic": WeatherScript(
        title="Stalled car, traffic passes in the next lane",
        start=650.0,
        hazard=110.0,
        actors=_stalled_in_traffic,
    ),
    "089_wrong_way_car": WeatherScript(
        title="Car comes the wrong way down our lane",
        start=1850.0,
        hazard=110.0,
        actors=_wrong_way_car,
    ),
}


def load(name: str, condition: str) -> RainScene:
    """Load a scene of the city street."""
    road = CityRoad()
    scene = RainScene(name, SCENES[name], road, condition, "city_rain", SPEED, APPROACH, give_up=10.6)
    scene.posts = road.poles(*scene.built)
    return scene
