"""Collisions with other road users, and when a run is over."""

import math

import numpy as np

from smokedrive.config import STEP
from smokedrive.scenes.actors import PERSON, ActorState
from smokedrive.scenes.base import Scene
from smokedrive.sim.vehicle import Car

CAR_LENGTH, CAR_WIDTH = 4.9, 1.95
CAR_CENTRE = 1.4  # the middle of the car is this far ahead of the rear axle

SECONDS_AFTER_CRASH = 1.0
SECONDS_OFF_ROAD = 2.0
# A run goes on for this many metres behind the finish line, so that a car that never brakes reaches what is just ahead.
RUN_ON = 25.0


class Outcome:
    """Watches one run.

    footprints: {role: (length, width, centre x, centre y)} of the road users, measured on their 3-D models.
    """

    def __init__(self, scene: Scene, footprints: dict):
        """Start with a clean slate."""
        self.scene, self.footprints = scene, footprints
        self.collisions = {}  # role -> first contact
        self.stopped_since = self.off_road_since = None

    def contacts(self, t: float, car: Car, actors: list[ActorState]) -> list[dict]:
        """Find the road users and obstacles that touch our car now, and whether it is our fault."""
        ours = (car.x + CAR_CENTRE * math.cos(car.yaw), car.y + CAR_CENTRE * math.sin(car.yaw))
        events = []
        for actor in actors:
            length, width, cx, cy = self.footprints[actor.role]
            cos, sin = math.cos(actor.yaw), math.sin(actor.yaw)
            theirs = (actor.x + cx * cos - cy * sin, actor.y + cx * sin + cy * cos)
            if not boxes_overlap(ours, car.yaw, CAR_LENGTH, CAR_WIDTH, theirs, actor.yaw, length, width):
                continue
            # Two cars that meet get several metres into each other in one step: go back to where they first touched.
            moved = self._last_step(actor.role, t)
            heading = np.array([math.cos(car.yaw), math.sin(car.yaw)])
            approach = (np.zeros(2) if moved is None else moved) - car.speed * STEP * heading
            for centre in (theirs - approach * share for share in np.linspace(0.0, 1.0, 11)):
                if not boxes_overlap(ours, car.yaw, CAR_LENGTH, CAR_WIDTH, centre, actor.yaw, length, width):
                    break
                ahead = float((centre - ours) @ heading)
            # Driving into something that stands still is our fault wherever we touch it. A person is small: in one
            # step a fast car can get from short of them to level with them.
            moving = car.speed > 0.5
            hit_person = moving and actor.model == PERSON
            hit_standing = moving and moved is not None and math.hypot(*moved) < 0.01
            at_fault = ahead > CAR_LENGTH / 4 or hit_person or hit_standing
            events.append({"role": actor.role, "at_fault": at_fault})
        for thing in self.scene.obstacles:
            theirs = (thing.x, thing.y), thing.yaw, thing.length, thing.width
            if boxes_overlap(ours, car.yaw, CAR_LENGTH, CAR_WIDTH, *theirs):
                events.append({"role": thing.name, "at_fault": True})
        for event in events:
            self.collisions.setdefault(event["role"], {"t": t, "at_fault": event["at_fault"]})
        return events

    def _last_step(self, role: str, t: float) -> np.ndarray | None:
        """Look up in the script of the scene how far a road user moved in the last step, in x and y."""
        start = max(t - STEP, 0.0)
        places = [(a.x, a.y) for time in (start, start + STEP) for a in self.scene.actors(time) if a.role == role]
        return np.subtract(places[1], places[0]) if len(places) == 2 else None

    def off_road(self, car: Car) -> bool:
        """Check whether our car has left the road."""
        return not is_between(car.lateral, self.scene.on_road)

    def is_over(self, t: float, car: Car) -> bool:
        """Check whether the run should end: after a crash, behind the finish, after a long stop or far off the road."""
        self.stopped_since = _since(self.stopped_since, t, car.speed < 0.2)
        self.off_road_since = _since(self.off_road_since, t, not is_between(car.lateral, self.scene.give_up))
        first_contact = min((c["t"] for c in self.collisions.values()), default=None)
        return (
            car.s > self.scene.finish_s + RUN_ON
            or _lasted(first_contact, t, SECONDS_AFTER_CRASH)
            or _lasted(self.stopped_since, t, self.scene.stop_after)
            or _lasted(self.off_road_since, t, SECONDS_OFF_ROAD)
        )


def is_between(value: float, limits: tuple[float, float]) -> bool:
    """Check whether a value is within two limits."""
    return bool(limits[0] <= value <= limits[1])


def _since(start: float | None, t: float, active: bool) -> float | None:
    """Keep track of when something started."""
    if not active:
        return None
    return t if start is None else start


def _lasted(start: float | None, t: float, seconds: float) -> bool:
    """Check whether something has been going on for long enough."""
    return start is not None and t - start >= seconds


def boxes_overlap(
    centre1: tuple[float, float],
    yaw1: float,
    length1: float,
    width1: float,
    centre2: tuple[float, float],
    yaw2: float,
    length2: float,
    width2: float,
) -> bool:
    """Check whether two rotated rectangles overlap (separating axis test)."""
    axes = [
        np.array(a) for yaw in (yaw1, yaw2) for a in ((math.cos(yaw), math.sin(yaw)), (-math.sin(yaw), math.cos(yaw)))
    ]
    between = np.asarray(centre2) - np.asarray(centre1)
    for axis in axes:
        reach1 = length1 / 2 * abs(axis @ axes[0]) + width1 / 2 * abs(axis @ axes[1])
        reach2 = length2 / 2 * abs(axis @ axes[2]) + width2 / 2 * abs(axis @ axes[3])
        if abs(between @ axis) > reach1 + reach2:
            return False
    return True
