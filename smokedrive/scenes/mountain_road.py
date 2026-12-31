"""The mountain road, a stretch of US-50 built from public elevation and road data."""

import numpy as np

from smokedrive.paths import DATA
from smokedrive.scenes.road import Road

MOUNTAIN_ROAD = DATA / "mountain_road.npz"
PAVED_SHOULDER = 1.5


class MountainRoad(Road):
    """The road with its guardrails, trees and terrain. It has one lane in each direction."""

    def __init__(self):
        """Load the road."""
        data = np.load(MOUNTAIN_ROAD)
        width = float(data["lane_width"])
        super().__init__(data["road_s"], data["road_xy"], data["road_z"], data["road_heading"], width, -width / 2)
        self.guardrail_left, self.guardrail_right = data["rail_left"], data["rail_right"]
        self.trees = data["trees"]
        self.grid_x, self.grid_y, self.terrain = data["grid_x"], data["grid_y"], data["Z"]

    def terrain_z(self, x: float | np.ndarray, y: float | np.ndarray) -> np.ndarray:
        """Get the height of the terrain, interpolated on its 2.5 m grid."""
        fx = np.clip((np.asarray(x) - self.grid_x[0]) / (self.grid_x[1] - self.grid_x[0]), 0, len(self.grid_x) - 1.001)
        fy = np.clip((np.asarray(y) - self.grid_y[0]) / (self.grid_y[1] - self.grid_y[0]), 0, len(self.grid_y) - 1.001)
        i, j = fy.astype(int), fx.astype(int)
        a, b = fy - i, fx - j
        z = self.terrain
        return (
            z[i, j] * (1 - a) * (1 - b)
            + z[i, j + 1] * (1 - a) * b
            + z[i + 1, j] * a * (1 - b)
            + z[i + 1, j + 1] * a * b
        )

    def surface_z(self, x: float, y: float, s_hint: float | None = None) -> float:
        """Get the height of the ground under a car: the road on the pavement, the terrain next to it."""
        s, lateral = self.project(x, y, s_hint)
        if abs(lateral) < self.lane_width + PAVED_SHOULDER:
            return float(self.centre_line(s)[2])
        return float(self.terrain_z(x, y))
