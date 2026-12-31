"""The city street as a whole: its parts in the order in which they are placed."""

import numpy as np
from pxr import Usd

from smokedrive.scenes.rain_road import CityRoad
from smokedrive.sim.rain import buildings, street
from smokedrive.sim.rain.materials import Materials
from smokedrive.sim.rain.plants import add_plants, scatter_band
from smokedrive.weather.rain_conditions import RainCondition

TREES = [f"Trees/{name}" for name in ("Red_Maple", "White_Ash", "Scarlet_Oak", "Red_Ash")]
FAR_TREES = [f"Trees/{name}" for name in ("Red_Maple", "Scarlet_Oak", "White_Ash")]
HEDGES = [f"Shrub/{name}" for name in ("Barberry", "Rhododendron")]


def add_city_street(
    stage: Usd.Stage,
    road: CityRoad,
    first: float,
    last: float,
    materials: Materials,
    condition: RainCondition,
    rng: np.random.Generator,
) -> tuple[list, list]:
    """Build the stretch from `first` to `last`; get the parked cars and the lenses of street lamps and signals."""
    s = np.arange(first, last + 0.1, 2.0)
    streets = road.cross_streets_between(first, last)
    street.add_surfaces(stage, road, s, streets, materials)
    street.add_cross_streets(stage, road, streets, materials, condition)
    lenses = street.add_signals(stage, road, first, last, materials)
    lenses += street.add_street_lamps(stage, road, first, last, materials, condition)
    street.add_wires(stage, road, first, last, materials)
    # from here on the order matters, because it decides which random numbers each part gets
    looks = buildings.building_materials(stage, materials, condition)
    built = buildings.add_frontages(stage, road, first, last, streets, materials, looks, condition, rng)
    add_street_trees(stage, road, first, last, streets, rng)
    add_hedges(stage, road, first, last, streets, rng)
    buildings.add_skyline(stage, road, first, last, streets, looks, rng)
    add_far_trees(stage, road, first, last, streets, rng)
    street.add_furniture(stage, road, first, last, streets, materials, condition, looks["glass"])
    parked = buildings.add_parked_cars(stage, road, first, last, built, rng)
    return parked, lenses


def add_street_trees(
    stage: Usd.Stage, road: CityRoad, first: float, last: float, streets: list, rng: np.random.Generator
):
    """Plant trees in the planting strips, between the lamps."""
    at, lateral = [], []
    for side in (-1, 1):
        for s in np.arange(first - 30.0, last + 200.0, 21.0):
            s = s + rng.uniform(-3, 3) + (6.0 if side > 0 else 0.0)
            after_lamp = (s - (0.0 if side < 0 else 23.0)) % 46.0
            if road.near_cross_street(s, 12, streets) or min(after_lamp, 46.0 - after_lamp) < 5.0 or rng.random() < 0.2:
                continue
            at.append(s)
            lateral.append(-13.3 if side < 0 else 15.2)
    at = np.clip(np.asarray(at), 1.0, road.s[-1] - 1.0)
    x, y, z, _ = road.pose(at, np.asarray(lateral))
    n = len(at)
    places = np.stack([x, y, z + road.kerb_height - 0.1], 1)
    height, which = rng.uniform(8.5, 13.0, n), rng.integers(0, 4, n)
    add_plants(stage, "/World/Veg/StreetTrees", TREES, places, height, which, rng.uniform(0, 2 * np.pi, n))


def add_hedges(stage: Usd.Stage, road: CityRoad, first: float, last: float, streets: list, rng: np.random.Generator):
    """Plant stretches of hedge behind the sidewalks."""
    s = np.arange(max(first - 30.0, 1.0), min(last + 150.0, road.s[-1] - 1), 1.3)
    s = s[(np.sin(s / 37.0) > 0.2) & np.array([not road.near_cross_street(q, 10, streets) for q in s])]
    lateral = np.where(np.sin(s / 91.0) > 0, 14.3, -14.4) + rng.normal(0, 0.1, len(s))
    x, y, z, _ = road.pose(s, lateral)
    n = len(s)
    places = np.stack([x, y, z + road.kerb_height - 0.05], 1)
    # three numbers for two kinds: add_plants wraps around, so two thirds of the hedge is Barberry
    height, which = rng.uniform(0.9, 1.4, n), rng.integers(0, 3, n)
    add_plants(stage, "/World/Veg/Hedges", HEDGES, places, height, which, rng.uniform(0, 2 * np.pi, n))


def add_far_trees(stage: Usd.Stage, road: CityRoad, first: float, last: float, streets: list, rng: np.random.Generator):
    """Scatter tree crowns behind the buildings."""
    x, y, z, s, _ = scatter_band(
        road, rng, max(first - 150.0, 1.0), min(last + 500.0, road.s[-1] - 1), 38.0, 260.0, 0.0011
    )
    keep = np.array([all(abs(q - c) > 14 for c in streets) for q in s])
    x, y, z = x[keep], y[keep], z[keep]
    n = len(x)
    places = np.stack([x, y, z], 1)
    height, which = rng.uniform(9.0, 17.0, n), rng.integers(0, 3, n)
    add_plants(stage, "/World/Veg/FarTrees", FAR_TREES, places, height, which, rng.uniform(0, 2 * np.pi, n))
