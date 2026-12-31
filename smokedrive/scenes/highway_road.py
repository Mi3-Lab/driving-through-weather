"""The highways: divided roads that are generated from a few numbers, with the land around them.

The centre line runs in the middle of the median. Our side of the highway has negative offsets, traffic on the other
side comes towards us. Lanes are counted from the median, starting at 0; our car starts in lane 1.
"""

from dataclasses import dataclass

import numpy as np

from smokedrive.scenes.road import Road, integrate

LANE_WIDTH = 3.66
OUR_LANE = 1
ROAD_LENGTH = 3400.0
OVERPASS_AHEAD = 760.0  # metres from our start to the bridge over the road
PIER_COLUMNS = (-4.2, 0.0, 4.2)  # each row of columns under the bridge, in metres along the road
COLUMN_RADIUS = 0.55
CULVERT = (128.0, 204.0)  # metres from our start; guardrails stand on both sides here


@dataclass(frozen=True)
class CrossSection:
    """How one half of the highway is built, in metres, from the middle outwards."""

    median: float  # half of its width
    inner_shoulder: float
    lanes: int
    outer_shoulder: float
    barrier: bool = False  # a concrete barrier instead of a grass median
    wall: float | None = None  # distance of the sound walls from the middle


RURAL = CrossSection(median=9.0, inner_shoulder=1.2, lanes=2, outer_shoulder=3.0)


@dataclass(frozen=True)
class Landscape:
    """The land along a highway.

    wave_height  height of the long waves in the road, in metres
    hills        (height, distance over which they rise, offset) of the hills beside the road
    roughness    height of the smaller bumps
    """

    section: CrossSection
    wave_height: float
    hills: tuple[float, float, float] = (0.0, 1.0, 0.0)
    roughness: float = 0.9


LANDSCAPES = {
    "grassland": Landscape(RURAL, wave_height=4.5, hills=(20.0, 380.0, 0.25)),
    "desert": Landscape(RURAL, wave_height=2.5, hills=(9.0, 520.0, 0.25)),
    "foothills": Landscape(RURAL, wave_height=7.0, hills=(40.0, 260.0, 0.40)),
    "canyon": Landscape(RURAL, wave_height=9.0, hills=(70.0, 150.0, 0.60)),
    "orchard": Landscape(RURAL, wave_height=1.2, hills=(1.5, 600.0, 0.25), roughness=0.25),
    "woodland": Landscape(RURAL, wave_height=5.0, hills=(14.0, 260.0, 0.25)),
    "soundwall": Landscape(CrossSection(0.35, 3.0, 2, 3.0, barrier=True, wall=17.2), wave_height=2.0),
    "valley": Landscape(CrossSection(0.35, 2.4, 3, 3.0, barrier=True), wave_height=0.8),
}


class HighwayRoad(Road):
    """A highway: straight at first, then one long bend through the part that is driven."""

    def __init__(self, landscape: str, curvature: float, ego_start: float, seed: int):
        """Generate the road. `curvature` is 1 / radius of the bend, positive to the left."""
        self.landscape_name, self.landscape = landscape, LANDSCAPES[landscape]
        self.section = section = self.landscape.section
        self.curvature = curvature
        self.first_line = section.median + section.inner_shoulder  # the yellow line
        self.paved_edge = self.first_line + section.lanes * LANE_WIDTH + section.outer_shoulder
        self.guardrail_offset = self.paved_edge + 0.55
        self.overpass_s = ego_start + OVERPASS_AHEAD if section.barrier else None

        s = np.arange(0.0, ROAD_LENGTH + 1.0, 1.0)
        bend = [0, ego_start - 380, ego_start - 180, ego_start + 900, ego_start + 1150, ROAD_LENGTH]
        heading = 0.6 + integrate(np.interp(s, bend, [0, 0, curvature, curvature, 0, 0]))
        xy = np.stack([integrate(np.cos(heading)), integrate(np.sin(heading))], 1)
        phase, wave = 0.37 * seed, self.landscape.wave_height
        z = wave * np.sin(2 * np.pi * s / 1500.0 + phase) + 0.25 * wave * np.sin(2 * np.pi * s / 520.0 + 2.1 * phase)
        super().__init__(s, xy, z, heading, LANE_WIDTH, -self.lane_offset(OUR_LANE))

        self.hills = Bumps(1000 + seed, 1600.0, ((420.0, 1.0), (170.0, 0.42)))
        self.mounds = Bumps(2000 + seed, 1600.0, ((60.0, 1.0), (24.0, 0.45)))
        self.clods = Bumps(3000 + seed, 260.0, ((7.0, 1.0), (2.6, 0.5)))

    def lane_offset(self, lane: int) -> float:
        """Get how far the middle of a lane is from the centre line, on either side."""
        return self.first_line + (lane + 0.5) * LANE_WIDTH

    def usable_width(self, side: float) -> float:
        """Get how far from the road things can be placed. Inside a bend the offsets would cross at its centre."""
        bends_away = self.curvature * side <= 0
        return 1500.0 if bends_away else min(1500.0, 0.72 / abs(self.curvature))

    def surface_z(self, x: float, y: float, s_hint: float | None = None) -> float:
        """Get the height of the ground under a car."""
        return float(self.ground_height(*self.project(x, y, s_hint)))

    def pier_offsets(self) -> tuple[float, float, float]:
        """Get how far the three rows of columns under the bridge are from the centre line."""
        beside = self.paved_edge + (1.6 if self.section.wall else 2.4)
        return 0.0, -beside, beside

    # ---- terrain ----

    def ground_height(self, s: float | np.ndarray, lateral: float | np.ndarray) -> np.ndarray:
        """Get the height of the ground: the road itself on the pavement, the land beside it elsewhere."""
        s, lateral = np.broadcast_arrays(np.asarray(s, float), np.asarray(lateral, float))
        distance = np.abs(lateral)
        beside = distance - self.paved_edge
        if self.landscape_name == "soundwall":
            land = self._land_behind_walls(s, lateral)
        elif self.landscape_name == "valley":
            land = self._valley_floor(s, lateral)
        else:
            land = self._open_land(s, lateral)
        if self.overpass_s is not None:
            land = land + self._overpass_ramps(s, distance)
        ground = np.where(distance < self.section.median, self._median(s, lateral), np.where(beside > 0, land, 0.0))
        return np.interp(s, self.s, self.z) + ground

    def _median(self, s: np.ndarray, lateral: np.ndarray) -> np.ndarray:
        """A shallow grass ditch, or flat ground under a barrier."""
        if self.section.barrier:
            return np.zeros_like(lateral)
        distance, half = np.abs(lateral), self.section.median
        ditch = -1.05 * np.cos(np.clip(distance / (half - 0.6), 0, 1) * np.pi / 2) ** 2
        edge = -0.04 * _rise((half - distance) / 0.6)
        return ditch + edge + 0.05 * self.clods(s, lateral) * _rise((half - 1.0 - distance) / 2.0)

    def _open_land(self, s: np.ndarray, lateral: np.ndarray) -> np.ndarray:
        """A ditch along the road, then hills."""
        beside = np.abs(lateral) - self.paved_edge
        away = np.maximum(beside, 0.0)
        height, rise_over, offset = self.landscape.hills
        ditch = -0.05 - 1.0 * _rise(beside / 7.0) + 1.0 * _rise((beside - 8.0) / 8.0)
        hills = height * _rise((away - 14.0) / rise_over) * (self.hills(s, lateral) + offset)
        mounds = self.landscape.roughness * _rise((away - 10.0) / 40.0) * self.mounds(s, lateral)
        land = ditch + hills + mounds + 0.07 * _rise(away / 2.0) * self.clods(s, lateral)
        if self.landscape_name == "woodland":  # the road is cut into a slope that falls to the right
            land = land + np.where(lateral > 0, 3.0, -1.8) * _rise((away - 9.0) / 18.0)
        return land

    def _land_behind_walls(self, s: np.ndarray, lateral: np.ndarray) -> np.ndarray:
        """A planted strip that rises to the sound walls, and city ground behind them."""
        distance, wall = np.abs(lateral), self.section.wall
        beside = distance - self.paved_edge
        strip = -0.04 + 0.9 * _rise(beside / 3.2) + 0.03 * _rise(np.maximum(beside, 0.0) / 1.5) * self.clods(s, lateral)
        behind = 0.5 * _rise((distance - wall - 1.0) / 30.0)
        mounds = 0.5 * _rise((distance - wall) / 60.0) * self.mounds(s, lateral)
        return strip + behind + mounds + 6.0 * _rise((distance - 260.0) / 500.0) * (self.hills(s, lateral) + 0.2)

    def _valley_floor(self, s: np.ndarray, lateral: np.ndarray) -> np.ndarray:
        """Flat fields with a shallow ditch, and low hills far away."""
        beside = np.abs(lateral) - self.paved_edge
        away = np.maximum(beside, 0.0)
        ditch = -0.05 - 0.7 * _rise(beside / 6.0) + 0.7 * _rise((beside - 7.0) / 7.0)
        mounds = 0.3 * _rise((away - 10.0) / 40.0) * self.mounds(s, lateral)
        hills = 9.0 * _rise((away - 350.0) / 700.0) * (self.hills(s, lateral) + 0.3)
        return ditch + mounds + 0.05 * _rise(away / 2.0) * self.clods(s, lateral) + hills

    def _overpass_ramps(self, s: np.ndarray, distance: np.ndarray) -> np.ndarray:
        """The earth ramps that lead up to the bridge over the highway."""
        ramp = 6.6 * _rise((distance - self.paved_edge - 4.0) / 16.0)
        if self.section.wall:
            ramp = ramp * _rise((distance - self.section.wall - 0.5) / 6.0)
        return _rise(1.0 - np.abs(s - self.overpass_s) / 26.0) * ramp


class Bumps:
    """Random smooth bumps, a sum of layers given as (size, height)."""

    def __init__(self, seed: int, half_width: float, layers: tuple):
        """Draw the random numbers."""
        rng = np.random.default_rng(seed)
        self.half_width = half_width
        self.layers = [
            (size, rng.normal(size=(int(ROAD_LENGTH / size) + 3, int(2 * half_width / size) + 3)) * height)
            for size, height in layers
        ]

    def __call__(self, s: np.ndarray, lateral: np.ndarray) -> np.ndarray:
        """Get the height at positions along and beside the road."""
        total = np.zeros(np.broadcast(s, lateral).shape)
        for size, grid in self.layers:
            row = np.clip(s / size, 0, grid.shape[0] - 1.001)
            column = np.clip((lateral + self.half_width) / size, 0, grid.shape[1] - 1.001)
            i, j = row.astype(int), column.astype(int)
            a, b = _rise(row - i), _rise(column - j)
            near = grid[i, j] * (1 - b) + grid[i, j + 1] * b
            far = grid[i + 1, j] * (1 - b) + grid[i + 1, j + 1] * b
            total = total + near * (1 - a) + far * a
        return total


def _rise(x: np.ndarray) -> np.ndarray:
    """Go smoothly from 0 to 1 as x goes from 0 to 1, for arrays."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)
