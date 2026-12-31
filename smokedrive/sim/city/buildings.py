"""The buildings: fronts from a kit of windows and doors, and plain walls for the rest."""

import math

import numpy as np
from pxr import Usd

from smokedrive.scenes.city_layout import (
    BAY,
    BUILDING_DEPTH,
    DOORS,
    FLOOR_HEIGHT,
    GROUND_FLOOR,
    STYLES,
    TINTS,
    Building,
    CityLayout,
)
from smokedrive.scenes.city_streets import KERB_HEIGHT
from smokedrive.sim.city.materials import Materials
from smokedrive.sim.city.models import Model, tint
from smokedrive.sim.city.polygons import Polygons
from smokedrive.sim.usd import scatter

FRONTS = "/World/Buildings/Fronts"
KIT = "modular_urban_apartments_facade"
KIT_COLUMNS = dict(zip(STYLES, (8.0, 12.0, 16.0, 20.0)))  # x of each style in the kit; its floors are 4 m apart
FLOORS = 4  # door, two kinds of windows, top floor
PLASTER = ((0.88, 0.88, 0.88), (0.70, 0.82, 0.96), (0.52, 0.60, 0.72), (0.80, 0.70, 0.62))

BOTTOM = KERB_HEIGHT - 0.02
FIRST_FLOOR = KERB_HEIGHT + GROUND_FLOOR
EDGE_WIDTH = 0.3  # of the raised edge of the roof


def add_buildings(stage: Usd.Stage, layout: CityLayout, materials: Materials):
    """Add all buildings."""
    kit, number = load_kit(stage)
    which, positions, yaws = [], [], []
    walls = [Polygons(3.0) for _ in materials.walls]
    roofs, interiors, concrete, steps = Polygons(), Polygons(), Polygons(2.0), Polygons(1.5)
    for building in layout.buildings:
        if building.facade:
            for k, bay in enumerate(building.facade):
                corner = building.start + building.along * k * BAY
                for floor, piece in enumerate(bay):
                    which.append(number[piece])
                    positions.append((*corner, FIRST_FLOOR + FLOOR_HEIGHT * floor))
                    yaws.append(math.atan2(building.along[1], building.along[0]))
            add_steps(building, steps)
        add_walls(building, walls[building.side_wall], roofs, interiors, concrete)
    scatter(stage, FRONTS, kit, np.array(which), np.array(positions), np.ones(len(which)), np.array(yaws))
    for k, wall in enumerate(walls):
        wall.create(stage, f"/World/Buildings/Walls{k}", materials.walls[k])
    roofs.create(stage, "/World/Buildings/Roofs", materials.roof)
    interiors.create(stage, "/World/Buildings/Interiors", materials.interior)
    concrete.create(stage, "/World/Buildings/Concrete", materials.concrete)
    steps.create(stage, "/World/Buildings/Steps", materials.concrete)


def load_kit(stage: Usd.Stage) -> tuple[list, dict]:
    """Load every piece of the kit in every colour. Returns the models and the number of each (style, floor, tint)."""
    model = Model(KIT)
    paths, number = [], {}
    for style, x in KIT_COLUMNS.items():
        for floor in range(FLOORS):
            z = 4.0 * floor
            keep = {name for name, box in model.parts.items() if _belongs(name, sum(box) / 2 - (x, 0.0, z))}
            for k in range(TINTS):
                path = f"{FRONTS}/{style}{floor}_{k}"
                number[style, floor, k] = len(paths)
                paths.append(model.load(stage, path, keep, (-x, 0.0, -z)))
                tint(stage, f"{path}/Body/_materials/{KIT}_plaster/Image_Texture", PLASTER[k])
    return paths, number


def _belongs(name: str, middle: np.ndarray) -> bool:
    """Check whether a part of the kit belongs to the piece at the origin, leaving out loose ornaments."""
    x, y, z = middle
    inside = -0.45 < x < 3.45 and -0.6 < y < 1.2 and -0.3 < z < 3.6
    return inside and not name.startswith(("dado", "base", "cornice_", "crown_"))


def add_steps(building: Building, steps: Polygons):
    """Add three steps in front of the door."""
    left, right = DOORS[building.facade[building.door][0][0]]
    for k in range(3):
        middle = building.door_middle() + building.out * (0.15 + 0.3 * k)
        steps.add_box(middle, building.along, right - left + 0.5, 0.3, BOTTOM, FIRST_FLOOR - 0.2 * k)


def add_walls(building: Building, walls: Polygons, roofs: Polygons, interiors: Polygons, concrete: Polygons):
    """Add everything but the windows and doors."""
    along, out = building.along, building.out
    a, b = building.start, building.start + along * building.width
    eaves = FIRST_FLOOR + FLOOR_HEIGHT * building.floors
    top = eaves + 0.35 + building.roof

    if building.facade:
        interiors.add_wall(a - out * 0.35, b - out * 0.35, FIRST_FLOOR, eaves)  # dark rooms behind the windows
        base = out * 0.04
        concrete.add_wall(a + base, b + base, BOTTOM, FIRST_FLOOR + 0.02)
        concrete.add_flat([a, b, b + base, a + base], FIRST_FLOOR + 0.02)
    else:
        walls.add_wall(a, b, KERB_HEIGHT, eaves)
    if building.pier > 0.02:
        if building.first:
            concrete.add_wall(a - along * building.pier, a, BOTTOM, top)
        if building.last:
            concrete.add_wall(b, b + along * building.pier, BOTTOM, top)

    back = out * BUILDING_DEPTH
    if not building.first:
        corner = a + along * 0.04  # not in the same plane as the front of a building around the corner
        walls.add_wall(corner, corner - back, KERB_HEIGHT, top)
    if not building.last:
        corner = b - along * 0.04
        walls.add_wall(corner, corner - back, KERB_HEIGHT, top)
    walls.add_wall(a - back, b - back, KERB_HEIGHT, top)
    edge = out * EDGE_WIDTH
    walls.add_wall(a - edge, b - edge, eaves - 0.02, top)
    walls.add_flat([a, b, b - edge, a - edge], top)
    roofs.add_flat([a, b, b - back, a - back], eaves - 0.25 + building.roof)
