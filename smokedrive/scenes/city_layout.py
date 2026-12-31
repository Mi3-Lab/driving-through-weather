"""Where everything in the city stands: buildings, trees, street furniture, parked cars and marks on the road.

Only near the route, except for the buildings. All of it comes from one random number generator, so a route always gets
the same city as in the dataset, as long as the order of the random numbers does not change. Nothing here needs Isaac
Sim: the simulator draws what this file lists, and the scorer uses the same list to see what our car has touched.
"""

import math
from dataclasses import dataclass, field
from functools import partial

import numpy as np

from smokedrive.scenes.city_streets import (
    CORNER_RADIUS,
    EAST_WEST,
    EDGE,
    KERB,
    LANE_WIDTH,
    NORTH_SOUTH,
    SIDEWALK,
    STOP_STREET,
    CityRoad,
)

SEED = 20261209
NEAR = 210.0  # metres from the route, up to where there are details

# ---- buildings ----
AREAWAY = 1.4  # between the sidewalk and the front of the buildings, for the steps
BAY = 3.0  # width of one column of windows
BUILDING_DEPTH = 11.0
GROUND_FLOOR, FLOOR_HEIGHT = 0.60, 3.0  # above the sidewalk
TINTS = 4  # colours of the plaster
SIDE_WALLS = 3  # materials of the walls without windows

# Four styles of windows and doors, and where in its bay the door of each style is
STYLES = ("cl", "cs", "cd", "os")
DOORS = {
    "cl": (0.45999908447265625, 2.540004849433899),
    "cs": (0.7599971294403076, 2.240002930164337),
    "cd": (0.940000057220459, 2.0600003004074097),
    "os": (1.6900001764297485, 2.8100003004074097),
}

# ---- parked cars, and their lengths and widths ----
PARKED = {
    "c300": (5.040000251386365, 2.04),
    "ct5": (4.920000050020763, 1.95),
    "escalade": (5.0500000116673895, 2.15),
    "rr": (5.0000000621474845, 2.05),
    "evoque": (4.370000050564243, 2.04),
    "tahoe": (5.13, 2.46),
    "rrs": (4.79000005953729, 1.97),
    "range_rover": (4.879999999999999, 2.04),
}
PARKED_AT = KERB - 1.12  # the middle of a parked car, from the middle of the street


@dataclass(frozen=True)
class Block:
    """The land between the streets, including its sidewalks."""

    x0: float
    x1: float
    y0: float
    y1: float

    def sides(self, inset: float = 0.0) -> list[tuple[np.ndarray, np.ndarray]]:
        """Get the start and end of the sides that face a street, counterclockwise, moved inwards from the kerb."""
        x0, x1 = (x if abs(x) >= EDGE - 1 else x + move for x, move in ((self.x0, inset), (self.x1, -inset)))
        y0, y1 = (y if abs(y) >= EDGE - 1 else y + move for y, move in ((self.y0, inset), (self.y1, -inset)))
        corners = [np.array(corner) for corner in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        faces_street = [self.y0 > -EDGE + 1, self.x1 < EDGE - 1, self.y1 < EDGE - 1, self.x0 > -EDGE + 1]
        return [(corners[k], corners[(k + 1) % 4]) for k in range(4) if faces_street[k]]


@dataclass
class Building:
    """One building.

    start, along, out   its left front corner, the direction of its front and the direction to the street
    bays, floors        its size
    facade              None for a plain front far from the route, or (style, floor, tint) of every piece of the front:
                        floor 0 is a door, 1 and 2 are windows, 3 is the top floor
    door                the bay with the door
    side_wall           which material the walls without windows have
    first, last         whether it is the first or last one on its side of the block
    pier                width of the concrete pier between the first or last building and the corner
    roof                how much the edge of the roof is raised
    """

    start: np.ndarray
    along: np.ndarray
    out: np.ndarray
    bays: int
    floors: int
    facade: list[list[tuple]] | None
    door: int
    side_wall: int
    first: bool
    last: bool
    pier: float
    roof: float

    @property
    def width(self) -> float:
        """Get the length of its front."""
        return self.bays * BAY

    def door_middle(self) -> np.ndarray:
        """Get the point on the ground in the middle of the door."""
        left, right = DOORS[self.facade[self.door][0][0]]
        return self.start + self.along * (self.door * BAY + (left + right) / 2)


@dataclass
class Patch:
    """A rectangle on the road: its middle, direction, length and width."""

    x: float
    y: float
    along: tuple[float, float]
    length: float
    width: float
    shift: float = 0.0  # moves the image on it, so that no two look the same


@dataclass
class Thing:
    """A tree, a parked car or a piece of street furniture. The height is only given for trees."""

    kind: str
    x: float
    y: float
    yaw: float
    height: float = 0.0


@dataclass
class CityLayout:
    """Everything in the city, see the names below."""

    road: CityRoad
    blocks: list[Block] = field(default_factory=list)
    repairs: list[Patch] = field(default_factory=list)
    stains: list[Patch] = field(default_factory=list)
    paint: list[Patch] = field(default_factory=list)
    manholes: list[Thing] = field(default_factory=list)
    buildings: list[Building] = field(default_factory=list)
    trees: list[Thing] = field(default_factory=list)
    tree_pits: list[Patch] = field(default_factory=list)
    furniture: list[Thing] = field(default_factory=list)
    parked: list[Thing] = field(default_factory=list)

    def __post_init__(self):
        """Lay out the whole city."""
        self.rng = np.random.default_rng(SEED)
        self.blocks = _blocks()
        self._add_road_wear()
        self._add_paint()
        for block in self.blocks:
            for start, end in block.sides(inset=SIDEWALK + AREAWAY):
                self._add_buildings(start, end)
        for block in self.blocks:
            for start, end in block.sides():
                self._add_sidewalk(start, end)
        self._add_entrances()
        self._add_parked_cars()

    def is_near(self, x: float, y: float, extra: float = 0.0) -> bool:
        """Check whether a point is close enough to the route to need details."""
        return self.road.distance_to(x, y) < NEAR + extra

    # ---- road ----

    def _add_road_wear(self):
        """Add repaired asphalt, stains and manholes to all streets."""
        rng = self.rng
        for axis, across in _streets():
            crossings = NORTH_SOUTH if axis == 0 else EAST_WEST
            along, left = ((1.0, 0.0), (0.0, 1.0)) if axis == 0 else ((0.0, 1.0), (-1.0, 0.0))
            for u in np.arange(-300.0, 300.0, 9.0):
                x, y = (u, across) if axis == 0 else (across, u)
                if min(abs(u - c) for c in crossings) < KERB + 1.0 or self.road.distance_to(x, y) > NEAR:
                    continue

                beside = partial(_beside, x, y, left)
                kind = rng.random()
                if kind < 0.30:  # a repaired spot, or a long narrow one where a pipe was laid
                    spot = kind < 0.22
                    length = rng.uniform(2.0, 7.0) if spot else rng.uniform(10.0, 26.0)
                    width = rng.uniform(1.0, 2.6) if spot else rng.uniform(0.5, 0.9)
                    lateral = rng.uniform(-3.8, 3.8) if spot else rng.uniform(-3.0, 3.0)
                    self.repairs.append(Patch(*beside(lateral), along, length, width))
                if rng.random() < 0.5:
                    lateral = rng.choice([-4.6, 4.6, -1.65, 1.65]) + rng.uniform(-0.3, 0.3)
                    sx, sy = beside(lateral)
                    sx, sy = sx + along[0] * rng.uniform(-3, 3), sy + along[1] * rng.uniform(-3, 3)
                    size = 2 * rng.uniform(0.5, 1.3)
                    self.stains.append(Patch(sx, sy, (1.0, 0.0), size, size))
                if rng.random() < 0.16:
                    self.manholes.append(Thing("manhole", *beside(rng.choice([-1.2, 0.3, 2.0])), rng.uniform(0, 6.28)))

    def _add_paint(self):
        """Add the crosswalks of the junction in the middle and the stop lines at the stop signs."""

        def bar(x: float, y: float, along: tuple[float, float], length: float):
            """Add one white bar."""
            self.paint.append(Patch(x, y, along, length, 0.5, self.rng.random()))

        away = KERB + CORNER_RADIUS + 1.6
        for k in np.arange(-4.4, 4.5, 1.1):
            bar(k, -away, (0.0, 1.0), 2.6)
            bar(k, away, (0.0, 1.0), 2.6)
            bar(-away, k, (1.0, 0.0), 2.6)
            bar(away, k, (1.0, 0.0), 2.6)
        for side in (1.0, -1.0):
            bar(side * (LANE_WIDTH / 2 + 0.2), STOP_STREET - side * (KERB + 1.2), (1.0, 0.0), LANE_WIDTH + 0.3)

    # ---- beside the road ----

    def _add_buildings(self, start: np.ndarray, end: np.ndarray):
        """Fill one side of a block with buildings."""
        rng = self.rng
        length = float(np.linalg.norm(end - start))
        along = (end - start) / length
        out = np.array([along[1], -along[0]])
        bays = int(length // BAY)
        pier = (length - bays * BAY) / 2
        done = 0
        while done < bays:
            width = int(min(bays - done, rng.integers(2, 5)))
            if bays - done - width == 1:
                width += 1
            floors = int(rng.choice([3, 4, 4, 5]))
            style = STYLES[int(rng.integers(len(STYLES)))]
            second = STYLES[int(rng.integers(len(STYLES)))] if rng.random() < 0.35 else style
            tint = int(rng.integers(TINTS))
            wall = int(rng.integers(SIDE_WALLS))
            door = int(rng.integers(width))
            corner = start + along * (pier + done * BAY)
            facade = None
            if self.is_near(*(corner + along * (width * BAY / 2)), extra=60.0):
                facade = [
                    [
                        (second if bay % 2 else style, floor, tint)
                        for floor in [0 if bay == door else 1, *(1 if j % 2 else 2 for j in range(1, floors - 1)), 3]
                    ]
                    for bay in range(width)
                ]
            first, last = done == 0, done + width >= bays
            roof = rng.uniform(0.0, 0.35)
            building = Building(corner, along, out, width, floors, facade, door, wall, first, last, pier, roof)
            self.buildings.append(building)
            done += width

    def _add_sidewalk(self, start: np.ndarray, end: np.ndarray):
        """Add trees, lamps and furniture to one side of a block."""
        rng = self.rng
        length = float(np.linalg.norm(end - start))
        along = (end - start) / length
        inwards = np.array([-along[1], along[0]])
        yaw = math.atan2(along[1], along[0])

        def add(kind: str, distance: float, from_kerb: float, turned: float):
            """Add one piece of furniture."""
            x, y = start + along * distance + inwards * from_kerb
            self.furniture.append(Thing(kind, x, y, yaw + turned))

        u = 13.0 + rng.uniform(0, 5)
        while u < length - 12.0:
            x, y = start + along * u + inwards * 0.95
            if self.is_near(x, y):
                height = rng.uniform(8.0, 11.5)
                if len(self.trees) % 2 == 0:
                    add("lamp", u + 7.5, 0.7, math.pi / 2)
                self.trees.append(Thing("tree", x, y, rng.uniform(0, 6.28), height))
                self.tree_pits.append(Patch(x, y, tuple(along), 1.5, 1.24))
            u += rng.uniform(13.0, 19.0)
        if not self.is_near(*(start + along * length / 2), extra=40.0):
            return
        add("hydrant", rng.uniform(18, length - 18), 0.6, math.pi / 2)
        for kind, distance, from_kerb in (
            ("can", 8.5, 0.8),
            ("cabinet_small", 10.5, 3.2),
            ("cabinet_large", length - 11.0, 3.2),
            ("can", length - 8.5, 0.8),
            ("bench", length / 2 + 9.0, 3.1),
        ):
            if rng.random() < 0.7:
                add(kind, distance, from_kerb, (math.pi if kind == "bench" else 0.0) + rng.uniform(-0.1, 0.1))

    def _add_entrances(self):
        """Add planters and trash bags next to some of the doors."""
        rng = self.rng
        for building in self.buildings:
            if building.facade is None:
                continue
            door, along, out = building.door_middle(), building.along, building.out
            kind = rng.random()
            side = along * (1.0 if rng.random() < 0.5 else -1.0)
            if kind < 0.35:
                x, y = door + out * 0.45 + side * 1.25
                self.furniture.append(Thing("planter", x, y, math.atan2(along[1], along[0])))
            elif kind < 0.5:
                x, y = door + out * (AREAWAY + 2.9) + side * 1.6
                self.furniture.append(Thing("bag", x, y, rng.uniform(0, 6.28)))
                self.furniture.append(Thing("bag", x + 0.45, y + 0.2, rng.uniform(0, 6.28)))

    def _add_parked_cars(self):
        """Fill the parking lanes, but not close to the junctions."""
        rng = self.rng
        models = list(PARKED)
        for axis, across in _streets():
            crossings = NORTH_SOUTH if axis == 0 else EAST_WEST
            for side in (1.0, -1.0):
                u = -300.0 + rng.uniform(0, 4)
                while u < 300.0:
                    model = models[int(rng.integers(len(models)))]
                    length = PARKED[model][0]
                    middle, beside = u + length / 2, across + side * PARKED_AT
                    x, y = (middle, beside) if axis == 0 else (beside, middle)
                    free = min(abs(middle - c) for c in crossings) > KERB + CORNER_RADIUS + 5.0 + length / 2
                    if free and rng.random() < 0.72 and self.is_near(x, y):
                        # cars park in the direction of traffic, which keeps right
                        yaw = (math.pi if side > 0 else 0.0) if axis == 0 else side * math.pi / 2
                        dx, dy = rng.uniform(-0.12, 0.12) * (axis == 1), rng.uniform(-0.12, 0.12) * (axis == 0)
                        self.parked.append(Thing(model, x + dx, y + dy, yaw + rng.uniform(-0.02, 0.02)))
                    u += length + rng.uniform(0.7, 1.6)


def _beside(x: float, y: float, left: tuple[float, float], lateral: float) -> tuple[float, float]:
    """Get the point that is some metres to the left of another one."""
    return x + left[0] * lateral, y + left[1] * lateral


def _streets() -> list[tuple[int, float]]:
    """List all streets as (axis it runs along, position on the other axis)."""
    return [(0, y) for y in EAST_WEST] + [(1, x) for x in NORTH_SOUTH]


def _blocks() -> list[Block]:
    """List the land between the streets."""
    blocks = []
    for x0, x1 in _gaps(NORTH_SOUTH):
        for y0, y1 in _gaps(EAST_WEST):
            blocks.append(Block(x0, x1, y0, y1))
    return blocks


def _gaps(streets: tuple[float, ...]) -> list[tuple[float, float]]:
    """Get the space between parallel streets, from kerb to kerb."""
    starts = [-EDGE, *(c + KERB for c in streets)]
    ends = [*(c - KERB for c in streets), EDGE]
    return list(zip(starts, ends))
