"""Scripted road users: where each one is at a given time. They follow their script and do not react to our car."""

import math
from dataclasses import dataclass, field

from smokedrive.scenes.road import Road
from smokedrive.scenes.timing import smoothstep

FACING_US = math.pi
PERSON = "person"


@dataclass
class ActorState:
    """One road user at one moment, in road coordinates (s, lateral) and in the world."""

    role: str
    model: str
    s: float
    lateral: float
    x: float
    y: float
    z: float
    yaw: float
    lights: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Obstacle:
    """Something in our way that does not move: its kind, middle, direction, length and width."""

    name: str
    kind: str
    x: float
    y: float
    yaw: float
    length: float
    width: float


def place(
    road: Road,
    role: str,
    model: str,
    s: float,
    lateral: float,
    facing: float = 0.0,
    lights: dict | None = None,
) -> ActorState:
    """Put a road user on the road."""
    x, y, z, heading = (float(v) for v in road.pose(s, lateral))
    return ActorState(role, model, float(s), float(lateral), x, y, z, heading + facing, lights or {})


def blinking(t: float) -> bool:
    """Tell whether hazard lights are on: they switch every 0.4 s, and are on up to time 0."""
    return (max(0.0, t) % 0.8) < 0.4


def braking_to(start: float, speed: float, t: float, stop: float, deceleration: float) -> tuple[float, bool]:
    """Drive on at `speed` from `start`, then brake to a stop at `stop`; get the place at `t` and whether it brakes."""
    brake_at = stop - speed * speed / (2 * deceleration)
    brake_time = (brake_at - start) / speed
    if t <= brake_time:
        return start + speed * t, False
    braking = min(t - brake_time, speed / deceleration)
    return brake_at + speed * braking - 0.5 * deceleration * braking * braking, True


@dataclass(frozen=True)
class Track:
    """A road user that moves along keyframes (time in s, metres past the scene start, lateral offset in lane widths).

    Speeds are continuous between keyframes, and a moving car points where it is going. `facing` counts only while it
    stands still, and for people. `angle` is always added.
    """

    role: str
    model: str
    keyframes: tuple
    facing: float = 0.0
    angle: float = 0.0
    lights: tuple = ()

    def state(self, road: Road, scene_start: float, t: float) -> ActorState:
        """Work out where the road user is at a given time."""
        ds, lateral, speed, lateral_speed = interpolate(self.keyframes, t, road.lane_width)
        s = scene_start + ds
        facing = self.facing
        if abs(speed) > 1e-6 and self.model != PERSON:
            # A path beside the centre line is shorter on the inside of a bend and longer on the outside.
            before, after = float(road.centre_line(s - 1.0)[3]), float(road.centre_line(s + 1.0)[3])
            curvature = (after - before) / 2.0
            facing = math.atan2(lateral_speed, speed * (1.0 - curvature * lateral))
        lights = {name: blinking(t) if name in ("hazard", "red") else True for name in self.lights}
        return place(road, self.role, self.model, s, lateral, facing + self.angle, lights)


def parked(role: str, model: str, ds: float, lateral: float, **kwargs) -> Track:
    """Make a road user that does not move."""
    return Track(role, model, ((0, ds, lateral), (16, ds, lateral)), **kwargs)


def interpolate(keyframes: tuple, t: float, lane_width: float) -> tuple[float, float, float, float]:
    """Get distance, lateral offset, speed and lateral speed between keyframes, without overshooting or reversing."""
    t = max(float(keyframes[0][0]), min(float(keyframes[-1][0]), t))
    i = next((i for i in range(len(keyframes) - 1) if t <= keyframes[i + 1][0]), len(keyframes) - 2)
    a, b = keyframes[i], keyframes[i + 1]
    duration = float(b[0] - a[0])
    f = (t - a[0]) / duration
    slope_a, slope_b = _slope(keyframes, i), _slope(keyframes, i + 1)

    ds = (
        (2 * f**3 - 3 * f**2 + 1) * a[1]
        + (f**3 - 2 * f**2 + f) * duration * slope_a
        + (-2 * f**3 + 3 * f**2) * b[1]
        + (f**3 - f**2) * duration * slope_b
    )
    speed = (
        (6 * f**2 - 6 * f) * a[1]
        + (3 * f**2 - 4 * f + 1) * duration * slope_a
        + (-6 * f**2 + 6 * f) * b[1]
        + (3 * f**2 - 2 * f) * duration * slope_b
    ) / duration
    lateral = (a[2] + (b[2] - a[2]) * smoothstep(f)) * lane_width
    lateral_speed = (b[2] - a[2]) * lane_width * 6.0 * f * (1.0 - f) / duration
    return ds, lateral, speed, lateral_speed


def _slope(keyframes: tuple, i: int) -> float:
    """Get the speed at a keyframe, which is 0 where the direction changes."""

    def segment(k: int) -> float:
        """Mean speed between keyframe k and the next one."""
        return (keyframes[k + 1][1] - keyframes[k][1]) / (keyframes[k + 1][0] - keyframes[k][0])

    if i == 0:
        return segment(0)
    if i == len(keyframes) - 1:
        return segment(i - 1)
    before, after = segment(i - 1), segment(i)
    if before * after <= 0:
        return 0.0
    h0, h1 = keyframes[i][0] - keyframes[i - 1][0], keyframes[i + 1][0] - keyframes[i][0]
    w0, w1 = 2 * h1 + h0, h1 + 2 * h0
    return (w0 + w1) / (w0 / before + w1 / after)
