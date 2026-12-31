"""The two snowy roads: their centre lines, stored in data/snow, and the shape of the snow beside them.

The files also hold a grid with the heights of the land further away. Close to the road the ground is computed instead,
because ploughed snow banks and ditches are much finer than that grid.
"""

import numpy as np

from smokedrive.paths import DATA
from smokedrive.scenes.road import Road

STRIP = 40.0  # metres on both sides of the centre line within which the ground follows the road
SEA_LEVEL = 100.0  # height of the start of both roads
MEETS_WITHIN = 1000.0  # metres around the stored grid within which the coarse land changes over to its heights
STEP = 1.2  # rise per metre that no slope along the road reaches
# such steps are evened out over so many metres, from the first to the second distance from the road
SMOOTHED = ((60.0, 60.0, 160.0), (180.0, 300.0, 800.0))


class SnowRoad(Road):
    """A road with one lane in each direction, banks of ploughed snow on both sides and the land around it.

    paved            half the width of the pavement
    trees            x, y, z, yaw, size and species of every tree (N, 6)
    rail_right       along which points of the road a guardrail stands on the right
    grid_x, grid_y   where the heights in `terrain` belong; `from_road` is the distance of each point from the road
    """

    name: str
    paved: float

    def __init__(self):
        """Load the road."""
        data = np.load(DATA / "snow" / f"{self.name}.npz")
        width = float(data["lane_width"])
        super().__init__(data["road_s"], data["road_xy"], data["road_z"], data["road_heading"], width, -width / 2)
        self.rail_right, self.trees = data["rail_right"], data["trees"]
        self.grid_x, self.grid_y, self.terrain = data["grid_x"], data["grid_y"], data["Z"]
        self.from_road = data["from_road"]

    def surface_z(self, x: float, y: float, s_hint: float | None = None) -> float:
        """Get the height of the ground under a car: the road on the pavement, the snow next to it."""
        s, lateral = self.project(x, y, s_hint)
        if abs(lateral) <= self.paved:
            return float(self.centre_line(s)[2])
        return float(self.ground_z(np.array([x]), np.array([y]), np.array([s]), np.array([lateral]))[0])

    def ground_z(
        self, x: np.ndarray, y: np.ndarray, s: np.ndarray | None = None, lateral: np.ndarray | None = None
    ) -> np.ndarray:
        """Get the height of the snow at world points, whose road coordinates can be given to save time."""
        shape = np.shape(x)
        x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
        if s is None:
            s, lateral = self.project_coarse(x, y, every=2)
        s, lateral = np.asarray(s, float).ravel(), np.asarray(lateral, float).ravel()
        return self._ground_z(x, y, s, lateral).reshape(shape)

    def _ground_z(self, x: np.ndarray, y: np.ndarray, s: np.ndarray, lateral: np.ndarray) -> np.ndarray:
        """Compute that height for flat arrays."""
        raise NotImplementedError

    def land(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Get the heights on a grid with these axes."""
        return self.ground_z(*np.meshgrid(x, y))

    def land_to_horizon(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Get the heights on a coarse grid that reaches far beyond `terrain` and meets it at its border."""
        land = self.land(x, y)
        nearest_x, nearest_y = np.clip(x, *self.grid_x[[0, -1]]), np.clip(y, *self.grid_y[[0, -1]])
        missing = resampled(self.grid_x, self.grid_y, self.terrain, nearest_x, nearest_y)
        missing = missing - resampled(x, y, land, nearest_x, nearest_y)
        outside = np.hypot(x - nearest_x, (y - nearest_y)[:, None])
        return land + missing * (1 - ramp(outside, 0.0, MEETS_WITHIN))


class AlpineRoad(SnowRoad):
    """A mountain pass: rock on the left, a guardrail and a drop on the right, a crest at 1750 m."""

    name = "alpine"
    paved = 4.6

    def _ground_z(
        self, x: np.ndarray, y: np.ndarray, s: np.ndarray, lateral: np.ndarray, valley: np.ndarray | None = None
    ) -> np.ndarray:
        """Follow the road near it, the slope of the mountain further away and distant peaks beyond."""
        beside = np.abs(lateral)
        near = self.centre_line(s)[2] + self._cross_section(x, y, s, np.clip(lateral, -STRIP, STRIP))
        far = (self._valley(s, lateral) if valley is None else valley) + self._hills(x, y, beside)
        w = ramp(beside, STRIP - 6.0, STRIP)
        return near * (1 - w) + far * w

    def land(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Get the heights on a grid with these axes, without steps where the nearest point of the road jumps."""
        cell = x[1] - x[0]
        shape = len(y), len(x)
        x, y = (axis.ravel() for axis in np.meshgrid(x, y))
        s, lateral = self.project_coarse(x, y, every=2)
        beside = np.abs(lateral).reshape(shape)
        valley = self._valley(s, lateral).reshape(shape)
        slope = np.maximum(*(np.abs(part) for part in np.gradient(valley, cell)))
        for size, begin, end in SMOOTHED:
            at_step = np.minimum(3.0 * size / cell * blurred((slope > STEP).astype(float), size / cell), 1.0)
            valley = valley + (blurred(valley, size / cell) - valley) * at_step * ramp(beside, begin, end)
        return self._ground_z(x, y, s, lateral, valley.ravel()).reshape(shape)

    def _valley(self, s: np.ndarray, lateral: np.ndarray) -> np.ndarray:
        """Get the slope of the mountain that the road follows, up on the left and down on the right."""
        beside = np.abs(lateral)
        uphill, downhill = _slopes(s)
        along_slope = np.minimum(beside, 160.0) + 0.55 * np.clip(beside - 160.0, 0.0, 400.0)
        side = np.where(lateral >= 0, 0.3 + uphill * along_slope, -1.5 - downhill * along_slope)
        level = ramp(beside, 150.0, 420.0)
        return self.centre_line(s)[2] * (1 - level) + float(np.mean(self.z)) * level + side

    def _hills(self, x: np.ndarray, y: np.ndarray, beside: np.ndarray) -> np.ndarray:
        """Get the height of the bumps on that slope and of the distant peaks."""
        bumps = 9.0 * (fbm(x, y, 190.0, 3, 61) - 0.5) * ramp(beside, 12.0, 60.0)
        bumps = bumps + 2.4 * (fbm(x, y, 38.0, 3, 63) - 0.5) * ramp(beside, 9.0, 30.0)
        return bumps + _peaks(x, y) * ramp(beside, 140.0, 1500.0)

    def _cross_section(self, x: np.ndarray, y: np.ndarray, s: np.ndarray, lateral: np.ndarray) -> np.ndarray:
        """Get the height above the centre line: pavement, snow bank, then the cut or the drop."""
        beside, paved = np.abs(lateral), self.paved
        bank = np.where(lateral >= 0, self._bank_height(s, 1), self._bank_height(s, -1)) + _lumps(x, y) * (
            beside > paved + 0.6
        )
        z = -0.06 + ramp(beside, paved, paved + 0.4) * 0.12
        z = z + _bank_shape(beside, paved + 0.4, 3.2) * bank + 0.06 * ramp(beside, paved, paved + 0.2)
        uphill, downhill = _slopes(s)
        foot = paved + 3.6  # where the rock or the drop begins
        rough = (fbm(x, y, 6.0, 3, 9) - 0.5) * 1.6 * ramp(beside, foot, foot + 1.5)
        cut = np.minimum(0.12 + np.maximum(beside - foot, 0.0) * 1.6 + rough, 0.3 + uphill * beside)
        drop = np.maximum(0.12 - np.maximum(beside - foot, 0.0) * 0.75, -1.5 - downhill * beside)
        w = ramp(beside, foot - 0.8, foot)
        return z * (1 - w) + np.where(lateral >= 0, cut, drop) * w

    def _bank_height(self, s: np.ndarray, side: int) -> np.ndarray:
        """Get the height of the snow bank on the left (1) or right (-1)."""
        shift = 0.0 if side > 0 else 2.1
        height = 1.15 + 0.35 * np.sin(s / 23.0 + shift) + 0.20 * np.sin(s / 7.3 + 1.0 + shift)
        height = height + 0.10 * np.sin(s / 2.9 + shift)
        across = np.full_like(s, 7.0 * side)
        height = height + 0.55 * (fbm(s, across, 9.0, 3, 91) - 0.5) + 0.30 * (fbm(s, across, 2.2, 2, 93) - 0.5)
        return np.clip(height * (1.0 if side > 0 else 0.75), 0.35, 2.0)


class PrairieRoad(SnowRoad):
    """A straight highway through flat farmland, with wide shoulders and shallow ditches."""

    name = "prairie"
    paved = 6.1

    def _ground_z(self, x: np.ndarray, y: np.ndarray, s: np.ndarray, lateral: np.ndarray) -> np.ndarray:
        """Follow the road near it and the gentle waves of the fields further away."""
        near = self.centre_line(s)[2] + self._cross_section(x, y, s, np.clip(lateral, -STRIP, STRIP))
        waves = 5.0 * (fbm(x, y, 900.0, 3, 41) - 0.5) + 1.2 * (fbm(x, y, 160.0, 2, 43) - 0.5)
        field = SEA_LEVEL + waves + 0.25 * (fbm(x, y, 28.0, 2, 47) - 0.5)
        w = ramp(np.abs(lateral), 13.5, 22.0)
        return near * (1 - w) + field * w

    def _cross_section(self, x: np.ndarray, y: np.ndarray, s: np.ndarray, lateral: np.ndarray) -> np.ndarray:
        """Get the height above the centre line: pavement, a low snow bank and a ditch."""
        beside, paved = np.abs(lateral), self.paved
        bank = np.where(lateral >= 0, self._bank_height(s, 1), self._bank_height(s, -1))
        bank = bank + 0.5 * _lumps(x, y) * (beside > paved + 0.5)
        shoulder = ramp(beside, paved - 0.6, paved + 0.3) * 0.10
        ditch = -1.45 * ramp(beside, paved + 2.0, 13.5)
        return -0.06 + shoulder + _bank_shape(beside, paved + 0.3, 3.0) * bank + ditch

    def _bank_height(self, s: np.ndarray, side: int) -> np.ndarray:
        """Get the height of the snow bank on the left (1) or right (-1)."""
        shift = 0.0 if side > 0 else 2.1
        height = 0.38 + 0.16 * np.sin(s / 31.0 + shift) + 0.10 * np.sin(s / 9.1 + shift)
        height = height + 0.05 * np.sin(s / 3.3 + shift)
        across = np.full_like(s, 7.0 * side)
        height = height + 0.30 * (fbm(s, across, 8.0, 3, 95) - 0.5) + 0.14 * (fbm(s, across, 1.8, 2, 97) - 0.5)
        return np.clip(height, 0.12, 0.8)


def _bank_shape(beside: np.ndarray, start: float, width: float) -> np.ndarray:
    """Get the outline of a snow bank, 0..1: steep where the plough cut it, round on top, flat behind."""
    u = (beside - start) / width
    return ramp(u, 0.0, 0.17) * (1.0 - ramp(u, 0.36, 1.0))


def _lumps(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Get the height of the lumps in ploughed snow."""
    return (value_noise(x, y, 1.3, 5) - 0.5) * 0.22 + (value_noise(x, y, 0.45, 6) - 0.5) * 0.08


def _slopes(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Get how steep the mountain is above and below the pass."""
    uphill = np.clip(0.55 + 0.25 * np.sin(s / 140.0 + 0.7) + 0.12 * np.sin(s / 47.0 + 2.0), 0.18, 0.95)
    downhill = np.clip(0.50 + 0.20 * np.sin(s / 170.0 + 1.9), 0.25, 0.8)
    return uphill, downhill


def _peaks(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Get the height of the peaks in the distance."""
    ridge = 1.0 - np.abs(2.0 * fbm(x, y, 2600.0, 2, 71) - 1.0)
    crest = 1.0 - np.abs(2.0 * fbm(x, y, 1100.0, 3, 73) - 1.0)
    spur = 1.0 - np.abs(2.0 * fbm(x, y, 330.0, 3, 79) - 1.0)
    bumps = 70.0 * (fbm(x, y, 420.0, 3, 75) - 0.5) + 22.0 * (fbm(x, y, 150.0, 3, 77) - 0.5)
    return 620.0 * ridge**1.6 + 240.0 * (crest - 0.5) + bumps + 55.0 * spur**2 + 12.0 * (fbm(x, y, 70.0, 3, 81) - 0.5)


def blurred(heights: np.ndarray, sigma: float) -> np.ndarray:
    """Even out a grid of heights with a Gaussian of `sigma` cells; beyond its border it goes on as at the border."""
    reach = int(3 * sigma) + 1
    weights = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    weights /= weights.sum()
    for _ in range(2):
        padded = np.pad(heights, ((reach, reach), (0, 0)), mode="edge")
        heights = sum(w * padded[i : i + len(heights)] for i, w in enumerate(weights)).T
    return heights


def resampled(x: np.ndarray, y: np.ndarray, heights: np.ndarray, new_x: np.ndarray, new_y: np.ndarray) -> np.ndarray:
    """Get the heights of a grid with the axes x and y on a grid with other axes, by linear interpolation."""
    rows = np.stack([np.interp(new_x, x, row) for row in heights])
    return np.stack([np.interp(new_y, y, column) for column in rows.T], 1)


# ---- noise ----


def ramp(x: np.ndarray, start: float, end: float) -> np.ndarray:
    """Go smoothly from 0 to 1 between two values."""
    t = np.clip((np.asarray(x, float) - start) / (end - start), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def fbm(x: np.ndarray, y: np.ndarray, size: float, octaves: int, seed: int) -> np.ndarray:
    """Add up several layers of noise, each twice as fine and half as strong as the one before."""
    total, amplitude, norm = 0.0, 1.0, 0.0
    for octave in range(octaves):
        total = total + amplitude * value_noise(x, y, size / 2**octave, seed + 17 * octave)
        norm += amplitude
        amplitude *= 0.5
    return total / norm


def value_noise(x: np.ndarray, y: np.ndarray, size: float, seed: int) -> np.ndarray:
    """Get smooth noise between 0 and 1, with bumps of about `size` metres."""
    x, y = np.asarray(x, float) / size, np.asarray(y, float) / size
    i, j = np.floor(x), np.floor(y)
    u, v = x - i, y - j
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    low = _hash(i, j, seed) * (1 - u) + _hash(i + 1, j, seed) * u
    high = _hash(i, j + 1, seed) * (1 - u) + _hash(i + 1, j + 1, seed) * u
    return low * (1 - v) + high * v


def _hash(i: np.ndarray, j: np.ndarray, seed: int) -> np.ndarray:
    """Get a pseudo-random number for every point of a lattice."""
    h = (i.astype(np.int64) * 73856093) ^ (j.astype(np.int64) * 19349663) ^ (seed * 83492791)
    h = (h ^ (h >> 13)) * 1274126177
    return ((h ^ (h >> 16)) & 0xFFFF).astype(np.float64) / 65535.0
