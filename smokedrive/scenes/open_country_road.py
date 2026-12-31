"""The desert interstate and the farm road: their shape, the ground around them and the signs beside them.

Both roads are made up from a few curves and grades, so they need no stored data. On the desert interstate the centre
line is the middle of the median, and our carriageway lies to its right.
"""

from dataclasses import dataclass

import numpy as np

from smokedrive.scenes.road import Road, integrate


@dataclass(frozen=True)
class Sign:
    """A road sign: where it stands, what it says, how high its lower edge is and how strongly it reflects."""

    name: str
    s: float
    lateral: float
    kind: str
    image: str
    bottom: float
    reflects: float = 70.0


class OpenRoad(Road):
    """A road through open country.

    paved     offset from the centre line where the asphalt ends
    gravel    where the gravel shoulder ends and the natural ground begins
    profile   height of the ground beside the road above the road itself, by distance from the centre line
    hills     height in metres and size of the gentle hills far from the road
    humps     (where, height, width) of humps in the road
    """

    name: str
    paved: float
    gravel: float
    profile: tuple[list, list]
    hills: tuple[float, float]
    humps: tuple = ()
    length: float
    start_heading: float
    curvature: tuple[list, list]
    grade: tuple[list, list]

    def __init__(self, lane_width: float, lane_centre: float):
        """Build the centre line from the curvature and grade tables."""
        s = np.arange(0.0, self.length + 1.0, 1.0)
        heading = self.start_heading + integrate(np.interp(s, *self.curvature))
        xy = np.stack([integrate(np.cos(heading)), integrate(np.sin(heading))], 1)
        z = integrate(np.interp(s, *self.grade))
        for where, height, width in self.humps:
            z = z + height * np.exp(-0.5 * ((s - where) / width) ** 2)
        super().__init__(s, xy, z, heading, lane_width, lane_centre)

    def project_many(self, x: np.ndarray, y: np.ndarray) -> tuple:
        """Find distance along the road, offset, and distance to the road of many points."""
        x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
        s, lateral = self.project_coarse(x, y, every=8)
        beyond_end = np.maximum(0.0, np.maximum(self.s[0] - s, s - self.s[-1]))
        return s, lateral, np.hypot(lateral, beyond_end)

    def relief(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Get the height of the far hills above the grade of the road."""
        height, size = self.hills
        return (fbm(x / size, y / size, 4, 5) - 0.5) * 2 * height

    def ground_z(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Get the height of the ground at world points."""
        shape = np.shape(x)
        x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
        s, lateral, away = self.project_many(x, y)
        road_z = np.interp(np.clip(s, self.s[0], self.s[-1]), self.s, self.z)
        far = np.clip((away - 22.0) / 180.0, 0, 1)
        z = road_z + np.interp(np.abs(lateral), *self.profile) + far * far * (3 - 2 * far) * self.relief(x, y)
        return self._cut(z, road_z, s, lateral).reshape(shape)

    def _cut(self, z: np.ndarray, road_z: np.ndarray, s: np.ndarray, lateral: np.ndarray) -> np.ndarray:
        """Change the ground where something crosses the road."""
        return z

    def surface_z(self, x: float, y: float, s_hint: float | None = None) -> float:
        """Get the height of the ground under a car: the road up to the gravel, the terrain beyond."""
        s, lateral = self.project(x, y, s_hint)
        if abs(lateral) < self.gravel:
            return float(self.centre_line(s)[2])
        return float(self.ground_z(x, y))

    def signs(self, start: float) -> list[Sign]:
        """List the signs of a scene that starts at `start` metres."""
        raise NotImplementedError


class DesertRoad(OpenRoad):
    """A divided highway with two lanes each way and a wide dirt median, heading west over a low pass."""

    name = "desert"
    lane_width = 3.66
    median = 9.0  # half the width of the dirt median
    yellow = 10.2  # where the yellow line at the inner edge of each carriageway begins
    inner_lane = yellow + 0.15 + lane_width / 2
    outer_lane = yellow + 0.15 + 1.5 * lane_width
    divider = yellow + 0.15 + lane_width
    edge = (yellow + 0.15 + 2 * lane_width, yellow + 0.30 + 2 * lane_width)  # the white line at the right
    paved = 20.7
    gravel = 21.6
    profile = (
        [0.0, 4.0, 9.0, 21.6, 28.0, 31.0, 42.0, 70.0],
        [-0.9, -0.75, -0.02, -0.04, -1.25, -1.35, -0.5, 0.0],
    )
    hills = (5.0, 420.0)
    length, start_heading = 3600.0, np.pi * 0.985
    curvature = ([0, 1700, 1850, 2450, 2600, 3600], [0.0, 0.0, -1 / 1800.0, -1 / 1800.0, 0.0, 0.0])
    grade = ([0, 500, 1300, 1750, 2100, 3000, 3600], [0.004, 0.022, 0.026, -0.004, -0.030, -0.020, -0.005])

    def __init__(self):
        """Lay out the road."""
        super().__init__(self.lane_width, -self.outer_lane)

    def relief(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Add shallow dry washes to the hills."""
        wash = np.clip(1 - np.abs(fbm(x / 160.0, y / 160.0, 2, 9) - 0.5) * 14, 0, 1)
        return super().relief(x, y) - 1.2 * wash

    def signs(self, start: float) -> list[Sign]:
        """List the signs of a scene that starts at `start` metres."""
        right = -self.gravel
        return [
            Sign("speed", start - 60.0, right - 2.2, "speed", "speed_75", 2.1),
            Sign("dust", start + 40.0, right - 2.6, "warn", "blowing_dust", 1.8),
            Sign("guide", start + 330.0, right - 5.0, "guide", "rest_area", 2.2),
            Sign("mile", start + 150.0, right - 1.4, "mile", "mile_147", 1.2, 40.0),
            Sign("mile2", start + 150.0 + 1609.0 - 1100.0, right - 1.4, "mile", "mile_148", 1.2, 40.0),
        ]


class ValleyRoad(OpenRoad):
    """A farm road with one lane each way, a bridge over a canal and one left bend, heading east."""

    name = "valley"
    lane_width = 3.4
    edge = (lane_width, lane_width + 0.10)
    paved = 4.3
    gravel = 5.6
    profile = ([0.0, 5.6, 8.2, 9.4, 12.5, 30.0], [0.0, -0.05, -0.75, -0.80, -0.25, 0.0])
    hills = (0.35, 300.0)
    canal = 1000.0  # where the canal crosses
    humps = ((canal, 1.7, 42.0),)
    parapet, parapet_length = 4.9, 16.0  # offset of the walls of the bridge, and how far they reach from the canal
    pole_line = 13.4  # offset of the power poles on the left
    length, start_heading = 3000.0, 0.04
    curvature = ([0, 1350, 1430, 1680, 1760, 3000], [0.0, 0.0, 1 / 420.0, 1 / 420.0, 0.0, 0.0])
    grade = ([0, 600, 1400, 2200, 3000], [0.001, -0.002, 0.003, -0.001, 0.0])

    def __init__(self):
        """Lay out the road."""
        super().__init__(self.lane_width, -self.lane_width / 2)

    def _cut(self, z: np.ndarray, road_z: np.ndarray, s: np.ndarray, lateral: np.ndarray) -> np.ndarray:
        """Dig the canal, which the road bridges."""
        from_canal = np.abs(s - self.canal)
        trench = road_z - 2.6 * np.clip((7.0 - from_canal) / 3.5, 0, 1) - 0.4
        return np.where((from_canal < 7.0) & (np.abs(lateral) > 5.0), trench, z)

    def signs(self, start: float) -> list[Sign]:
        """List the signs of a scene that starts at `start` metres."""
        right = -self.gravel
        chevrons = [
            Sign(f"chevron{k}", float(s), right - 2.0, "chevron", "chevron_left", 1.3)
            for k, s in enumerate(np.arange(1440.0, 1700.0, 42.0))
        ]
        return [
            Sign("speed", start - 70.0, right - 1.3, "speed", "speed_55", 2.1),
            Sign("fog", start + 20.0, right - 1.5, "warn", "fog_area", 1.6),
            Sign("curve", 1230.0, right - 1.5, "warn", "curve_ahead", 1.6),
            Sign("narrow", self.canal - 120.0, right - 1.4, "warn", "narrow_bridge", 1.6),
            *chevrons,
        ]


def fbm(x: np.ndarray, y: np.ndarray, octaves: int, seed: int) -> np.ndarray:
    """Add up several layers of smooth noise, each twice as fine and half as strong as the one before."""
    total, amplitude, norm = 0.0, 1.0, 0.0
    for octave in range(octaves):
        total = total + amplitude * value_noise(x * 2**octave, y * 2**octave, seed + 17 * octave)
        norm += amplitude
        amplitude *= 0.5
    return total / norm


def value_noise(x: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """Get smooth noise between 0 and 1 with one bump per unit."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    i, j = np.floor(x), np.floor(y)
    u, v = x - i, y - j
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    low = _hash(i, j, seed) * (1 - u) + _hash(i + 1, j, seed) * u
    high = _hash(i, j + 1, seed) * (1 - u) + _hash(i + 1, j + 1, seed) * u
    return low * (1 - v) + high * v


def _hash(i: np.ndarray, j: np.ndarray, seed: int) -> np.ndarray:
    """Get a pseudo-random number for every point of a lattice."""
    h = (i.astype(np.int64) * 374761393 + j.astype(np.int64) * 668265263 + seed * 1442695041) & 0x7FFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0x7FFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0
