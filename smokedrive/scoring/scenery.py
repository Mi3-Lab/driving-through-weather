"""Does the car touch something solid beside the road?

A geometric test on the logged poses. The simulator lets the car drive through these things, so it does not react to the
contact. On the mountain road, tree trunks and guardrails count. On the highways it is guardrails, the concrete barrier,
sound walls and the columns of the bridge, but not the trees, which stand far from the road. In the city it is parked
cars, buildings, tree trunks and lamp posts, and on the country road only guardrails. The weather scenes list their
rails and posts themselves. Branches, bushes, rocks, signs and fences never count.
"""

import math
from dataclasses import dataclass

import numpy as np

from smokedrive.scenes.base import Scene
from smokedrive.scenes.city_layout import PARKED
from smokedrive.scenes.country_road import RAIL_END, RAIL_GAP, RAIL_START, CountryRoad
from smokedrive.scenes.highway_road import COLUMN_RADIUS, CULVERT, PIER_COLUMNS, HighwayRoad
from smokedrive.scenes.mountain_road import MountainRoad
from smokedrive.scenes.road import Road
from smokedrive.sim.outcome import CAR_CENTRE, CAR_LENGTH, CAR_WIDTH

# The two tree species of the mountain road: height in metres at scale 1, and trunk radius at bumper height per metre of
# tree height, both measured on the 3-D models.
TREE_HEIGHT = np.array([30.0, 22.0])
TRUNK_RADIUS_PER_METRE = np.array([0.013, 0.011])

CITY_TRUNK_PER_METRE = 0.045  # radius per metre of tree height; these trees have several stems
LAMP_RADIUS = 0.1

GUARDRAIL_OFFSET = 2.3  # distance of the rail from the lane edge on the mountain road
RAIL_THICKNESS, BARRIER_THICKNESS, WALL_THICKNESS = 0.10, 0.30, 0.23  # from the middle outwards
SUBSTEP = 0.5  # metres; between two logged poses the car is checked at least this often, so thin trees are not skipped


@dataclass
class Rail:
    """A guardrail or wall made of straight pieces: start and end points (N, 2)."""

    name: str
    start: np.ndarray
    end: np.ndarray
    thickness: float


@dataclass
class Scenery:
    """Everything solid beside a road: round posts, such as trees or columns, and rails."""

    post_name: str
    post_x: np.ndarray
    post_y: np.ndarray
    post_radius: np.ndarray
    rails: list[Rail]

    def first_contact(self, poses: list) -> tuple[int, str] | None:
        """Find the first step in which the car touches something, and what it is."""
        previous = None
        for index, pose in enumerate(poses):
            for x, y, yaw in _between(previous, pose):
                if self.touches_post(x, y, yaw):
                    return index, self.post_name
                for rail in self.rails:
                    if touches_rail(rail, x, y, yaw):
                        return index, rail.name
            previous = pose
        return None

    def touches_post(self, x: float, y: float, yaw: float) -> bool:
        """Check whether the car touches one of the posts."""
        near = np.flatnonzero((np.abs(self.post_x - x) < 10.0) & (np.abs(self.post_y - y) < 10.0))
        if not len(near):
            return False
        ahead, left = _to_car(np.stack([self.post_x[near], self.post_y[near]], 1), x, y, yaw)
        gap = np.hypot(np.maximum(abs(ahead) - CAR_LENGTH / 2, 0.0), np.maximum(abs(left) - CAR_WIDTH / 2, 0.0))
        return bool((gap <= self.post_radius[near]).any())


def touches_rail(rail: Rail, x: float, y: float, yaw: float) -> bool:
    """Check whether the car touches a rail, by clipping each of its pieces against the car's outline (Liang-Barsky)."""
    starts, ends = _to_car(rail.start, x, y, yaw), _to_car(rail.end, x, y, yaw)
    enters, leaves = np.zeros(len(rail.start)), np.ones(len(rail.start))
    touches = np.ones(len(rail.start), bool)
    for start, end, size in zip(starts, ends, (CAR_LENGTH, CAR_WIDTH)):
        half = size / 2 + rail.thickness
        length = end - start
        parallel = np.abs(length) < 1e-12
        touches &= ~parallel | (np.abs(start) <= half)
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = (-half - start) / length, (half - start) / length
        enters = np.where(parallel, enters, np.maximum(enters, np.minimum(a, b)))
        leaves = np.where(parallel, leaves, np.minimum(leaves, np.maximum(a, b)))
    return bool((touches & (enters <= leaves)).any())


def scenery_of(scene: Scene) -> Scenery:
    """Collect everything solid beside the road of a scene."""
    collect = {
        "mountain": _mountain_scenery,
        "highway": _highway_scenery,
        "city": _city_scenery,
        "country": _country_scenery,
    }
    return collect.get(scene.family, _listed_scenery)(scene)


def _mountain_scenery(scene: Scene) -> Scenery:
    """Collect the tree trunks and guardrails of the mountain road."""
    road: MountainRoad = scene.road
    x, y, _, _, scale, species = road.trees[:, :6].T
    species = species.astype(int) % 2
    radius = TRUNK_RADIUS_PER_METRE[species] * TREE_HEIGHT[species] * scale
    offset = road.lane_width + GUARDRAIL_OFFSET
    rails = [
        _rail("guardrail", road, side * offset, RAIL_THICKNESS, has_rail)
        for side, has_rail in ((1.0, road.guardrail_left), (-1.0, road.guardrail_right))
    ]
    return Scenery("tree", x, y, radius, rails)


def _highway_scenery(scene: Scene) -> Scenery:
    """Collect the barrier, walls, guardrails and bridge columns of a highway."""
    road: HighwayRoad = scene.road
    rails, columns = [], np.zeros((0, 2))
    if road.section.barrier:
        rails.append(_rail("barrier", road, 0.0, BARRIER_THICKNESS))
    if road.section.wall:
        rails += [_rail("wall", road, side * road.section.wall, WALL_THICKNESS) for side in (-1.0, 1.0)]
    else:
        first, last = (scene.ego_start + ahead for ahead in CULVERT)
        there = (road.s >= first) & (road.s <= last)
        rails += [_rail("guardrail", road, side * road.guardrail_offset, RAIL_THICKNESS, there) for side in (-1, 1)]
    if road.overpass_s is not None:
        along, across = np.meshgrid(PIER_COLUMNS, road.pier_offsets())
        x, y, _, _ = road.pose(road.overpass_s + along.ravel(), across.ravel())
        columns = np.stack([x, y], 1)
    return Scenery("column", *columns.T, np.full(len(columns), COLUMN_RADIUS), rails)


def _city_scenery(scene: Scene) -> Scenery:
    """Collect the parked cars, buildings, trees and lamp posts of the city."""
    layout = scene.layout
    rails = [
        Rail(
            "building",
            np.array([building.start for building in layout.buildings]),
            np.array([building.start + building.along * building.width for building in layout.buildings]),
            0.0,
        )
    ]
    for model, (length, width) in PARKED.items():
        cars = np.array([(car.x, car.y, car.yaw) for car in layout.parked if car.kind == model]).reshape(-1, 3)
        middle, along = cars[:, :2], np.stack([np.cos(cars[:, 2]), np.sin(cars[:, 2])], 1)
        reach = along * (length - width) / 2  # a line through the car that is half a width thick
        rails.append(Rail("parked car", middle - reach, middle + reach, width / 2))
    lamps = [thing for thing in layout.furniture if thing.kind == "lamp"]
    posts = layout.trees + lamps
    radius = [CITY_TRUNK_PER_METRE * tree.height for tree in layout.trees] + [LAMP_RADIUS] * len(lamps)
    return Scenery("post", np.array([p.x for p in posts]), np.array([p.y for p in posts]), np.array(radius), rails)


def _country_scenery(scene: Scene) -> Scenery:
    """Collect the guardrails of the country road. The railings of the bridge are obstacles of the scene."""
    road: CountryRoad = scene.road
    has_rail = (road.s >= RAIL_START) & (road.s <= RAIL_END)
    if road.bridge:
        first, last = road.bridge[0] - RAIL_GAP, road.bridge[1] + RAIL_GAP
        has_rail &= (road.s <= first) | (road.s >= last)
    rails = [_rail("guardrail", road, side * road.guardrail_offset, RAIL_THICKNESS, has_rail) for side in (-1, 1)]
    return Scenery("post", *np.zeros((3, 0)), rails)


def _listed_scenery(scene: Scene) -> Scenery:
    """Collect the rails and posts that a weather scene lists itself."""
    rails = [_rail(rail.name, scene.road, rail.offset, rail.thickness, rail.where) for rail in scene.rails]
    return Scenery("post", *np.asarray(scene.posts, float).reshape(-1, 3).T, rails)


def _rail(name: str, road: Road, offset: float, thickness: float, where: np.ndarray | None = None) -> Rail:
    """Make a rail that runs along the road, or only along the points of the road that are given."""
    x = road.xy[:, 0] - np.sin(road.heading) * offset
    y = road.xy[:, 1] + np.cos(road.heading) * offset
    points = np.stack([x, y], 1)
    first = np.arange(len(points) - 1) if where is None else np.flatnonzero(where[:-1] & where[1:])
    return Rail(name, points[first], points[first + 1], thickness)


def _to_car(points: np.ndarray, x: float, y: float, yaw: float) -> tuple[np.ndarray, np.ndarray]:
    """Convert world points to metres ahead and metres to the left of the middle of the car."""
    cos, sin = math.cos(yaw), math.sin(yaw)
    dx, dy = points[:, 0] - (x + CAR_CENTRE * cos), points[:, 1] - (y + CAR_CENTRE * sin)
    return dx * cos + dy * sin, -dx * sin + dy * cos


def _between(previous: tuple | None, pose: tuple) -> list[tuple]:
    """Fill in poses between two steps, so that a fast car cannot jump over a thin tree."""
    if previous is None:
        return [pose]
    (x0, y0, yaw0), (x1, y1, yaw1) = previous, pose
    n = max(1, math.ceil(math.hypot(x1 - x0, y1 - y0) / SUBSTEP))
    turned = (yaw1 - yaw0 + math.pi) % (2 * math.pi) - math.pi
    return [(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n, yaw0 + turned * k / n) for k in range(1, n + 1)]
