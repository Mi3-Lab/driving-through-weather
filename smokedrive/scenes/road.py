"""A road as a line of points, and everything that is measured along it.

World frame: x east, y north, z up, in metres. Road frame: s is the distance along the centre line, `lateral` the offset
from it, positive to the left of the direction of increasing s. We drive on the right, so our lane has a negative one.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Junction:
    """Where our route crosses another road: from and to which distance along it, and which way we go."""

    start: float
    end: float
    direction: str  # "left", "straight" or "right"


class Road:
    """The shape of a road. Each family of scenes adds its own surroundings."""

    junctions: list[Junction] = []

    def __init__(
        self,
        s: np.ndarray,
        xy: np.ndarray,
        z: np.ndarray,
        heading: np.ndarray,
        lane_width: float,
        lane_centre: float,
    ):
        """Take over the points of the centre line and where our lane is."""
        self.s, self.xy, self.z, self.heading = s, xy, z, heading
        self.spacing = s[1] - s[0]
        self.lane_width = lane_width
        self.lane_centre = lane_centre

    def centre_line(self, s: float | np.ndarray) -> tuple:
        """Get x, y, z and heading of points on the centre line."""
        s = np.clip(s, self.s[0], self.s[-1])
        x = np.interp(s, self.s, self.xy[:, 0])
        y = np.interp(s, self.s, self.xy[:, 1])
        return x, y, np.interp(s, self.s, self.z), np.interp(s, self.s, self.heading)

    def pose(self, s: float | np.ndarray, lateral: float | np.ndarray = 0.0) -> tuple:
        """Get x, y, z and heading of points `lateral` metres to the left of the centre line."""
        x, y, z, heading = self.centre_line(s)
        return x - np.sin(heading) * lateral, y + np.cos(heading) * lateral, z, heading

    def in_turn(self, s: float) -> bool:
        """Check whether a car at this distance is turning, or has just turned, at a junction."""
        return any(j.direction != "straight" and j.start <= s <= j.end + 10.0 for j in self.junctions)

    def lane_pose(self, s: float | np.ndarray) -> tuple:
        """Get x, y, z and heading of points in the middle of our lane."""
        return self.pose(s, self.lane_centre)

    def project(self, x: float, y: float, s_hint: float | None = None, window: float = 60.0) -> tuple[float, float]:
        """Find the distance along the road and the lateral offset of a world point."""
        first, last = 0, len(self.s)
        if s_hint is not None:
            first = max(0, int((s_hint - window - self.s[0]) / self.spacing))
            last = min(last, int((s_hint + window - self.s[0]) / self.spacing) + 1)
        offsets = self.xy[first:last] - np.array([x, y])
        k = first + int(np.argmin((offsets**2).sum(1)))
        heading = self.heading[k]
        dx, dy = x - self.xy[k, 0], y - self.xy[k, 1]
        along = dx * np.cos(heading) + dy * np.sin(heading)
        lateral = -dx * np.sin(heading) + dy * np.cos(heading)
        return self.s[k] + along, lateral

    def project_coarse(self, x: np.ndarray, y: np.ndarray, every: int) -> tuple[np.ndarray, np.ndarray]:
        """Project many points at once, each from the nearest of every `every`-th road point."""
        points = self.xy[::every]
        s, lateral = np.empty(len(x)), np.empty(len(x))
        for first in range(0, len(x), 8000):  # in parts, to limit the memory that the distances take
            part = slice(first, first + 8000)
            squared = (x[part, None] - points[None, :, 0]) ** 2 + (y[part, None] - points[None, :, 1]) ** 2
            k = np.argmin(squared, 1) * every
            heading = self.heading[k]
            dx, dy = x[part] - self.xy[k, 0], y[part] - self.xy[k, 1]
            s[part] = self.s[k] + dx * np.cos(heading) + dy * np.sin(heading)
            lateral[part] = -dx * np.sin(heading) + dy * np.cos(heading)
        return s, lateral

    def pitch(self, s: float, half_length: float = 1.5) -> float:
        """Get the pitch of a car that stands on the road, negative when the nose points up."""
        rise = float(self.centre_line(s + half_length)[2] - self.centre_line(s - half_length)[2])
        return -np.arctan2(rise, 2 * half_length)

    def surface_z(self, x: float, y: float, s_hint: float | None = None) -> float:
        """Get the height of the ground under a car."""
        return float(self.centre_line(self.project(x, y, s_hint)[0])[2])

    def bank_between(self, start: float, end: float, visibility: float, edge: float) -> dict:
        """Describe a smoke bank as the space between two planes across the road."""
        x0, y0, z0, h0 = (float(v) for v in self.centre_line(start))
        x1, y1, z1, h1 = (float(v) for v in self.centre_line(end))
        return {
            "p0": (x0, y0),
            "u0": (np.cos(h0), np.sin(h0)),
            "z0": z0,
            "slope": (z1 - z0) / (end - start),
            "p1": (x1, y1),
            "u1": (np.cos(h1), np.sin(h1)),
            "V": visibility,
            "edge": edge,
        }


def integrate(values: np.ndarray) -> np.ndarray:
    """Add up values that are 1 m apart with the trapezoid rule, starting at 0."""
    return np.concatenate([[0.0], np.cumsum((values[1:] + values[:-1]) / 2.0)])
