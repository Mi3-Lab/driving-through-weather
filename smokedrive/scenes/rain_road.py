"""The two rain roads: a highway through a conifer forest and a five-lane street through a town.

Both are computed from their bends and grades, nothing is stored. The forest road also has the shape of the land beside
it, and the street knows where its poles stand.
"""

import math

import numpy as np

from smokedrive.scenes.road import Road, integrate

LANE = 3.6


class RainRoad(Road):
    """A road of one of the rain scenes. Each of the two has its own subclass.

    name          "forest" or "city"
    paved         half the width of the pavement
    markings      of white and of yellow paint: (offset from the centre line, width, whether it is dashed)
    wet_width     half the width of the road on which rain drops can be seen
    rail_right    along which points of the road a guardrail stands on the right
    """

    name: str
    paved: float
    wet_width: float
    markings: tuple[tuple, tuple]

    def __init__(self, length: float, bends: list, heading: float, height: callable, lane_centre: float):
        """Make the centre line. `bends` are points (distance, curvature) between which the curvature changes evenly."""
        s = np.arange(0.0, length + 1.0, 1.0)
        knots, curvatures = zip(*bends)
        curvature = np.interp(s, knots, curvatures)
        turned = heading + integrate(curvature)
        x, y = integrate(np.cos(turned)), integrate(np.sin(turned))
        super().__init__(s, np.stack([x, y], 1), height(s), turned, LANE, lane_centre)
        self.curvature = curvature
        self.rail_right = np.zeros(len(s), bool)
        # noise of the land in road coordinates, every 8 m and every 2 m along the road, every 8 m out to 320 m
        self._coarse = _noise((len(s) // 8 + 2, 81), 20261207)
        self._fine = _noise((len(s) // 2 + 2, 81), 99, octaves=((2, 1.0), (4, 0.6)))

    def noise(self, s: np.ndarray, lateral: np.ndarray, fine: bool = False) -> np.ndarray:
        """Get the noise of the land at road coordinates."""
        values = self._fine if fine else self._coarse
        along = np.clip(np.asarray(s, float) / (2.0 if fine else 8.0), 0, values.shape[0] - 1.001)
        across = np.clip((np.asarray(lateral, float) + 320.0) / 8.0, 0, values.shape[1] - 1.001)
        i, j = along.astype(int), across.astype(int)
        a, b = along - i, across - j
        return (
            values[i, j] * (1 - a) * (1 - b)
            + values[i, j + 1] * (1 - a) * b
            + values[i + 1, j] * a * (1 - b)
            + values[i + 1, j + 1] * a * b
        )

    def ground_height(self, s: np.ndarray, lateral: np.ndarray) -> np.ndarray:
        """Get the height of the ground at road coordinates."""
        raise NotImplementedError


class ForestRoad(RainRoad):
    """A two-lane highway with shoulders, bends and hills, a cut slope on the left and a fill on the right."""

    name = "forest"
    paved = 5.4
    verge_end = 7.0  # offset at which the land beside the road begins
    wet_width = 5.4
    markings = (((-3.65, 0.12, False), (3.65, 0.12, False)), ((-0.10, 0.12, False), (0.10, 0.12, False)))

    def __init__(self):
        """Lay out the road."""
        starts = [0, 300, 380, 560, 640, 800, 880, 1080, 1160, 1500, 1580, 1800, 1880, 2100, 2180, 2400, 2480, 3000]
        curvatures = [0, 0, 1 / 320, 1 / 320, 0, 0, -1 / 260, -1 / 260, 0, 0, 1 / 400, 1 / 400, 0, 0]
        curvatures += [-1 / 300, -1 / 300, 0, 0]
        super().__init__(3000.0, list(zip(starts, curvatures)), 0.55, _forest_height, lane_centre=-1.8)
        # guardrail on the right where the fill is steep or the road bends
        self.rail_right = (self.slope_right(self.s) < -0.16) | (np.abs(self.curvature) > 1 / 500.0)
        beside = np.flatnonzero(self.rail_right)
        for gap in np.flatnonzero(np.diff(beside) > 1):
            if beside[gap + 1] - beside[gap] < 40:  # no gaps shorter than 40 m
                self.rail_right[beside[gap] : beside[gap + 1]] = True

    def slope_left(self, s: np.ndarray) -> np.ndarray:
        """Get how steeply the land rises on the left."""
        return 0.26 + 0.16 * np.sin(np.asarray(s) / 410.0 + 0.7)

    def slope_right(self, s: np.ndarray) -> np.ndarray:
        """Get how steeply the land falls on the right."""
        return -0.14 + 0.13 * np.sin(np.asarray(s) / 530.0 + 2.0)

    def ground_height(self, s: np.ndarray, lateral: np.ndarray) -> np.ndarray:
        """Get the height of road, shoulder, ditch and slopes."""
        s, lateral = np.broadcast_arrays(np.asarray(s, float), np.asarray(lateral, float))
        road = np.interp(s, self.s, self.z)
        beyond = np.abs(lateral) - self.verge_end
        out = np.maximum(beyond, 0.0)
        soft = 70.0 * np.tanh(out / 70.0)
        rise = self.slope_left(s) * np.maximum(soft - 1.5, 0.0) * (1 + 0.6 * np.tanh(out / 12.0))
        left = -0.55 * np.exp(-(((beyond - 1.3) / 0.9) ** 2)) + rise
        right = -0.25 * np.exp(-(((beyond - 1.0) / 0.8) ** 2)) + self.slope_right(s) * soft
        side = np.where(lateral > 0, left, right)
        rough = np.minimum(1.0, out / 12.0) * 2.2 * self.noise(s, lateral)
        rough = rough + np.minimum(1.0, out / 3.0) * 0.12 * self.noise(s, lateral, fine=True)
        shoulder = -0.05 * np.clip((np.abs(lateral) - self.paved) / (self.verge_end - self.paved), 0, 1)
        return road + np.where(beyond > 0, side + rough - 0.05, shoulder)


class CityRoad(RainRoad):
    """A street with two lanes each way and a turn lane, kerbs, planting strips, sidewalks and cross streets."""

    name = "city"
    paved = 9.0
    wet_width = 8.6
    kerb_height = 0.15
    walk_end = 12.8  # outer edge of the sidewalks
    cross_streets = (520.0, 920.0, 1320.0, 1720.0)
    cross_half_width = 7.5
    markings = (
        ((-5.40, 0.14, True), (5.40, 0.14, True)),
        ((-1.90, 0.12, False), (1.90, 0.12, False), (-1.70, 0.12, True), (1.70, 0.12, True)),
    )

    def __init__(self):
        """Lay out the street."""
        bends = list(zip([0, 1000, 1100, 1500, 1600, 2400], [0, 0, 1 / 800, 1 / 800, 0, 0]))
        super().__init__(2400.0, bends, 1.10, _city_height, lane_centre=-7.2)

    def ground_height(self, s: np.ndarray, lateral: np.ndarray) -> np.ndarray:
        """Get the height of road, sidewalks and the flat land behind them."""
        s, lateral = np.broadcast_arrays(np.asarray(s, float), np.asarray(lateral, float))
        beside = np.abs(lateral)
        step = np.where(beside < self.paved + 0.02, 0.0, self.kerb_height)
        far = np.clip((beside - self.walk_end) / 30.0, 0, 1)
        return np.interp(s, self.s, self.z) + step + 0.25 * far * self.noise(s, lateral)

    def near_cross_street(self, s: float, margin: float, streets: list) -> bool:
        """Tell whether a point is on a cross street or closer to it than `margin` metres."""
        return any(abs(s - street) < self.cross_half_width + margin for street in streets)

    # ---- the poles of the stretch from `first` to `last` ----

    def cross_streets_between(self, first: float, last: float) -> list[float]:
        """List the cross streets of a stretch."""
        return [street for street in self.cross_streets if first - 80 < street < last + 80]

    def street_lamps(self, first: float, last: float) -> list[tuple[str, float, int]]:
        """List the street lamps as (name, distance, side), on both sides and staggered."""
        streets = self.cross_streets_between(first, last)
        lamps = []
        for i, s in enumerate(np.arange(math.ceil((first - 40) / 46.0) * 46.0, last + 120.0, 46.0)):
            for side, shift in ((-1, 0.0), (1, 23.0)):
                here = float(s + shift)
                if not self.near_cross_street(here, 6, streets) and 0 < here < self.s[-1] - 5:
                    lamps.append((f"Light{i}_{'L' if side > 0 else 'R'}", here, side))
        return lamps

    def signals(self, first: float, last: float) -> list[tuple[str, float, int]]:
        """List the traffic lights as (name, distance, side), one on each far side of a cross street."""
        signals = []
        for n, street in enumerate(self.cross_streets_between(first, last)):
            signals.append((f"SignalA{n}", street + self.cross_half_width + 3.0, -1))
            signals.append((f"SignalB{n}", street - self.cross_half_width - 3.0, 1))
        return signals

    def utility_poles(self, first: float, last: float) -> list[float]:
        """List the distances of the poles that carry the wires, on the left."""
        poles = np.arange(math.ceil((first - 60) / 42.0) * 42.0 + 9.0, last + 200.0, 42.0)
        return [float(s) for s in poles if 0 < s < self.s[-1] - 5]

    def poles(self, first: float, last: float) -> np.ndarray:
        """Get x, y and radius of all poles a car can drive into (N, 3)."""
        poles = [(s, side * self.LAMP_POLE, 0.085) for _, s, side in self.street_lamps(first, last)]
        poles += [(s, side * self.SIGNAL_POLE, 0.13) for _, s, side in self.signals(first, last)]
        poles += [(s, self.UTILITY_POLE, 0.14) for s in self.utility_poles(first, last)]
        rows = []
        for s, lateral, radius in poles:
            x, y, _, _ = self.pose(s, lateral)
            rows.append((float(x), float(y), radius))
        return np.array(rows).reshape(-1, 3)

    # offsets of the poles from the centre line
    LAMP_POLE = 12.95
    SIGNAL_POLE = 10.3
    UTILITY_POLE = 13.6


def _forest_height(s: np.ndarray) -> np.ndarray:
    """Get the height of the forest road, with grades up to 6 %."""
    return 4.5 * np.sin(2 * np.pi * s / 800.0 + 0.4) + 1.5 * np.sin(2 * np.pi * s / 330.0 + 1.0)


def _city_height(s: np.ndarray) -> np.ndarray:
    """Get the height of the street, with grades up to 2 %."""
    return 2.2 * np.sin(2 * np.pi * s / 1100.0 + 0.3) + 0.5 * np.sin(2 * np.pi * s / 420.0)


def _noise(shape: tuple[int, int], seed: int, octaves: tuple = ((1, 1.0), (2, 0.5), (4, 0.25))) -> np.ndarray:
    """Make smooth noise by blending random values on coarse grids."""
    rng = np.random.default_rng(seed)
    out = np.zeros(shape)
    for fineness, strength in octaves:
        grid = rng.normal(size=(shape[0] // (8 // fineness) + 3, shape[1] // (8 // fineness) + 3))
        row = np.linspace(0, grid.shape[0] - 1.001, shape[0])
        column = np.linspace(0, grid.shape[1] - 1.001, shape[1])
        i, j = row.astype(int), column.astype(int)
        a, b = (row - i)[:, None], (column - j)[None, :]
        a, b = a * a * (3 - 2 * a), b * b * (3 - 2 * b)
        out += strength * (
            grid[i][:, j] * (1 - a) * (1 - b)
            + grid[i][:, j + 1] * (1 - a) * b
            + grid[i + 1][:, j] * a * (1 - b)
            + grid[i + 1][:, j + 1] * a * b
        )
    return out
