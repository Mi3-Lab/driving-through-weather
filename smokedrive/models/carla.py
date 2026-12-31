"""What SimLingo and ORION share. Both come from CARLA, where the position of a car is the centre of its body."""

import numpy as np

from smokedrive.scenes.base import Scene

CENTRE = 1.4  # metres from the rear axle, our origin, to the centre of the car
ROUTE_POINT_SPACING = 50.0  # CARLA's leaderboard describes a route by a few points, at most 200 m apart


def route_points(scene: Scene, length: float = 3000.0) -> tuple[np.ndarray, np.ndarray]:
    """Get route points along our lane, as distances along the road and as world points.

    As in CARLA there is one every 50 m, and one where each junction begins and ends.
    """
    s = scene.ego_start + np.arange(0.0, length, ROUTE_POINT_SPACING)
    junctions = [j for j in scene.road.junctions if j.start > scene.ego_start]
    if junctions:
        for j in junctions:
            s = s[(s < j.start) | (s > j.end)]
        ends = [at for j in junctions for at in (j.start, j.end)]
        s = np.unique(np.concatenate([s[s < scene.road.s[-1]], ends, scene.road.s[-1:]]))
    x, y, _, _ = scene.road.lane_pose(s)
    return s, np.stack([x, y], 1)


def route_commands(scene: Scene, s: np.ndarray) -> list[str]:
    """Say for each route point which way to go from there: "left", "straight" or "right" in a junction, or "follow"."""
    commands = []
    for at in s:
        here = [j.direction for j in scene.road.junctions if j.start <= at < j.end]
        commands.append(here[0] if here else "follow")
    return commands
