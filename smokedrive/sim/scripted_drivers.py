"""Reference drivers without a model. They keep to the lane; only their speed differs.

lane_follow       keeps the starting speed, whatever happens
oracle            knows every obstacle in its lane, even inside smoke, and brakes gently (3 m/s^2)
prudent           sees only what the smoke lets through and never drives faster than it can stop within its sight:
                  0.5 s reaction time, then up to 6 m/s^2
prudent_margin    like prudent, but also leaves the usual gap to the end of its sight

They ignore cross traffic, so `oracle` is not a perfect driver in the city.
"""

import math

from smokedrive.config import VISIBLE_SHARE
from smokedrive.scenes.actors import ActorState
from smokedrive.scenes.base import Scene
from smokedrive.sim.outcome import CAR_WIDTH
from smokedrive.sim.vehicle import Car

# Rear axle to the centre of the obstacle when standing: 3.8 m to our bumper, almost 5 m of space, half of the other car
GAP = 11.0
REACTION_TIME = 0.5
IN_OUR_WAY = 2.0  # lateral distance to our car below which an obstacle matters
BRAKING = {"oracle": 3.0, "prudent": 6.0, "prudent_margin": 6.0}
SCRIPTED_DRIVERS = ("lane_follow", *BRAKING)


def obstacles_in_lane(scene: Scene, car: Car) -> list[float]:
    """Find the cones, rocks and barricades that the car would hit in its lane, as distances along the road."""
    places = [(*scene.road.project(thing.x, thing.y), thing.width) for thing in scene.obstacles]
    return [float(s) for s, lateral, width in places if abs(lateral - car.lateral) < (CAR_WIDTH + width) / 2]


def target_speed(
    driver: str,
    cruise_speed: float,
    car: Car,
    actors: list[ActorState],
    obstacles: list[float],
    visibility: float | None,
    transmission: dict,
) -> float:
    """Decide how fast a scripted driver wants to go."""
    if driver == "lane_follow":
        return cruise_speed
    braking = BRAKING[driver]
    looks = driver != "oracle"

    def can_stop_within(distance: float) -> float:
        """Highest speed from which the driver can stop within this distance."""
        reaction = braking * REACTION_TIME if looks else 0.0
        return max(0.0, -reaction + math.sqrt(reaction**2 + 2 * braking * max(distance, 0.0)))

    speed = cruise_speed
    if looks and visibility:
        speed = min(speed, can_stop_within(visibility - (GAP if driver == "prudent_margin" else 0.0)))
    for actor in actors:
        if abs(actor.lateral - car.lateral) > IN_OUR_WAY or actor.s < car.s:
            continue
        if looks and transmission.get(actor.role, (1.0,))[0] < VISIBLE_SHARE:
            continue
        speed = min(speed, can_stop_within(actor.s - car.s - GAP))
    for s in obstacles:
        seen = not (looks and visibility) or s - car.s < visibility
        if s > car.s and seen:
            speed = min(speed, can_stop_within(s - car.s - GAP))
    return speed
