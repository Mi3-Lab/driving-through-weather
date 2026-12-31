"""The streets of the city scenes: a small grid of residential streets on flat ground, and one route through it.

The streets cross at x = -150, 0, 150 and y = -110, 0, 110. Each has two lanes without markings, a parking lane on both
sides and sidewalks. A route is the centre line of the streets it follows, so our lane is always to its right.
"""

import math

import numpy as np

from smokedrive.scenes.road import Junction, Road

LANE_WIDTH, PARKING_WIDTH = 3.3, 2.4
KERB = LANE_WIDTH + PARKING_WIDTH  # from the middle of the street
SIDEWALK = 3.6
KERB_HEIGHT = 0.15
CORNER_RADIUS = 4.5
NORTH_SOUTH = (-150.0, 0.0, 150.0)  # x of the streets that run north-south
EAST_WEST = (-110.0, 0.0, 110.0)  # y of the streets that run east-west
EDGE = 330.0  # the city ends here on all sides
STOP_STREET = EAST_WEST[0]  # the street with stop signs where ours meets it

RIGHT_TURN, LEFT_TURN = 9.65, 7.0  # radius of the route's centre line
LENGTH = 250.0  # from the first and last point of a route to the middle of the junction
SPACING = 0.5


class CityRoad(Road):
    """One route through the city.

    route   "right"        west, then right at the junction in the middle of the city
            "straight"     north across the same junction
            "stop_right"   north to a stop sign, then right
            "stop_left"    north to the same stop sign, then left
    """

    def __init__(self, route: str):
        """Lay out a route."""
        points, turn = _route(route)
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        along = np.concatenate([[0.0], np.cumsum(steps)])
        s = np.arange(0.0, along[-1], SPACING)
        xy = np.stack([np.interp(s, along, points[:, 0]), np.interp(s, along, points[:, 1])], 1)
        ahead = np.gradient(xy, axis=0)
        heading = np.unwrap(np.arctan2(ahead[:, 1], ahead[:, 0]))
        super().__init__(s, xy, np.zeros(len(s)), heading, LANE_WIDTH, -LANE_WIDTH / 2)
        if turn:
            self.junctions = [Junction(*turn, route.removeprefix("stop_"))]
        else:
            self.junctions = [Junction(LENGTH + y - KERB, LENGTH + y + KERB, "straight") for y in EAST_WEST[:2]]
        # flat ground, for smoke that hugs it
        self.grid_x = self.grid_y = np.arange(-400.0, 401.0, 50.0)
        self.terrain = np.zeros((len(self.grid_y), len(self.grid_x)))

    def distance_to(self, x: float, y: float) -> float:
        """Get the distance of a point from the route, to a few metres."""
        return float(np.sqrt(((self.xy[::8] - [x, y]) ** 2).sum(1)).min())


def _route(name: str) -> tuple[np.ndarray, tuple[float, float] | None]:
    """Get the points of a route, and from where to where along it the turn is."""
    r = LEFT_TURN if name == "stop_left" else RIGHT_TURN
    quarter = r * math.pi / 2
    if name == "right":
        turn = arc((r, r), r, -math.pi / 2, -math.pi)
        parts = [line((LENGTH, 0), (r, 0)), turn[1:], line((0, r), (0, LENGTH))[1:]]
        return np.concatenate(parts), (LENGTH - r, LENGTH - r + quarter)
    if name == "straight":
        return line((0, -LENGTH), (0, LENGTH)), None
    y = STOP_STREET
    start = line((0, y - 200.0), (0, y - r))
    if name == "stop_right":
        turn = arc((r, y - r), r, math.pi, math.pi / 2)
        return np.concatenate([start, turn[1:], line((r, y), (LENGTH, y))[1:]]), (200.0 - r, 200.0 - r + quarter)
    if name == "stop_left":
        turn = arc((-r, y - r), r, 0.0, math.pi / 2)
        return np.concatenate([start, turn[1:], line((-r, y), (-LENGTH, y))[1:]]), (200.0 - r, 200.0 - r + quarter)
    raise ValueError(f"unknown route {name!r}")


def line(start: tuple[float, float], end: tuple[float, float]) -> np.ndarray:
    """Get points on a straight line."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    n = max(2, round(float(np.linalg.norm(end - start)) / SPACING) + 1)
    return start + (end - start) * np.linspace(0, 1, n)[:, None]


def arc(centre: tuple[float, float], radius: float, first: float, last: float) -> np.ndarray:
    """Get points on an arc between two angles."""
    angles = np.linspace(first, last, max(8, int(abs(last - first) * radius / 0.25) + 1))
    return np.stack([centre[0] + radius * np.cos(angles), centre[1] + radius * np.sin(angles)], 1)
