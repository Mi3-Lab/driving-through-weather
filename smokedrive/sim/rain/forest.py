"""The forest highway: road, shoulders and slopes, guardrail, signs and the forest."""

import math

import numpy as np
from pxr import Usd

from smokedrive.scenes.forest import RAIL_OFFSET
from smokedrive.scenes.rain_road import ForestRoad
from smokedrive.sim.rain.materials import Materials, glowing
from smokedrive.sim.rain.plants import add_plants, scatter_band
from smokedrive.sim.rain.shapes import add_sign, strip
from smokedrive.sim.usd import add_box, add_boxes, create_mesh
from smokedrive.weather.rain_conditions import RainCondition

ROAD_IMAGE = (12.8, 120.0)  # width and length that the image of the road covers, in metres
EDGE_OF_RAIL = [(0.0, 0.50), (0.07, 0.545), (0.02, 0.59), (0.07, 0.635), (0.0, 0.68), (0.0, 0.50)]  # (inwards, up)


def add_forest_highway(
    stage: Usd.Stage,
    road: ForestRoad,
    first: float,
    last: float,
    materials: Materials,
    condition: RainCondition,
    rng: np.random.Generator,
):
    """Build the stretch of the forest highway from `first` to `last`."""
    s = np.arange(first, last + 0.1, 2.0)
    add_ground(stage, road, s, materials)
    add_guardrail(stage, road, s, materials)
    add_delineators(stage, road, first, last, materials, condition)
    add_signs(stage, road, first, last, materials, condition)
    add_forest(stage, road, first, last, rng)


def add_ground(stage: Usd.Stage, road: ForestRoad, s: np.ndarray, materials: Materials):
    """Add the road and the land on both sides."""
    across = [-5.4, -3.6, -1.8, 0.0, 1.8, 3.6, 5.4]
    strip(stage, "/World/Road/Asphalt", road, s, across, materials["road"], road_image=ROAD_IMAGE)
    height = road.ground_height
    for name, side in (("L", 1), ("R", -1)):
        gravel = side * np.array([5.4, 5.8, 6.2])
        verge = side * np.array([6.2, 6.6, 7.0, 7.5, 8.0, 8.5, 9.2, 10.0])
        slope = side * np.array([10, 12, 15, 19, 24, 30, 38, 48, 60, 75, 95, 120, 150, 190, 240.0])
        ground = f"/World/Terrain/{{}}{name}"
        strip(stage, ground.format("Gravel"), road, s, gravel, materials["gravel"], height=height, tile=2.0)
        strip(stage, ground.format("Verge"), road, s, verge, materials["grass"], height=height, tile=3.0)
        strip(stage, ground.format("Slope"), road, s[::2], slope, materials["floor"], height=height, tile=6.0)


def add_guardrail(stage: Usd.Stage, road: ForestRoad, s: np.ndarray, materials: Materials):
    """Add the guardrail on the right, along fills and bends."""
    there = np.interp(s, road.s, road.rail_right.astype(float)) > 0.5
    k = np.flatnonzero(there[:-1] & there[1:])
    if not len(k):
        return
    z = np.interp(s, road.s, road.z)
    corners = len(EDGE_OF_RAIL)
    points = np.empty((len(s), corners, 3))
    for j, (inwards, up) in enumerate(EDGE_OF_RAIL):
        x, y, _, _ = road.pose(s, RAIL_OFFSET + inwards)
        points[:, j] = np.stack([x, y, z + up - 0.03], 1)
    faces = [
        np.stack([k * corners + j, (k + 1) * corners + j, (k + 1) * corners + j + 1, k * corners + j + 1], 1)
        for j in range(corners - 1)
    ]
    path, steel = "/World/Rail/Beam", materials["steel"]
    create_mesh(stage, path, points.reshape(-1, 3), np.concatenate(faces), steel)
    posts = np.flatnonzero(there)
    x, y, _, heading = road.pose(s[posts], RAIL_OFFSET - 0.10)
    places = np.stack([x, y, z[posts] + 0.29], 1)
    add_boxes(stage, "/World/Rail/Posts", steel, places, (0.12, 0.16, 0.66), heading)


def add_delineators(
    stage: Usd.Stage,
    road: ForestRoad,
    first: float,
    last: float,
    materials: Materials,
    condition: RainCondition,
):
    """Add a white post with a reflector every 40 m on both sides, except where the guardrail stands."""
    brightness = 40.0 if not condition.dim else 700.0 / condition.sensitivity
    reflector = glowing(stage, "Reflector", (1.0, 1.0, 0.95), brightness)
    for i, s in enumerate(np.arange(math.ceil(first / 40.0) * 40.0, last, 40.0)):
        for side in (1, -1):
            if side == -1 and road.rail_right[int(np.clip(s, 0, len(road.s) - 1))]:
                continue
            x, y, _, heading = (float(v) for v in road.pose(s, side * 6.35))
            z = float(road.ground_height(s, side * 6.35))
            name = f"{i}_{'L' if side > 0 else 'R'}"
            path = f"/World/Furniture/Delin{name}"
            add_box(stage, path, (0.03, 0.10, 1.15), materials["white"], (x, y, z + 0.57), heading)
            path = f"/World/Furniture/DelinRefl{name}"
            add_box(stage, path, (0.035, 0.08, 0.12), reflector, (x, y, z + 1.0), heading)


def add_signs(
    stage: Usd.Stage,
    road: ForestRoad,
    first: float,
    last: float,
    materials: Materials,
    condition: RainCondition,
):
    """Add a speed limit near the start and a warning about 110 m before each bend."""
    add_sign(
        stage, "/World/Furniture/SignSpeed", road, first + 110.0, -7.3, "sign_speed_50.png", False, materials, condition
    )
    bend = np.abs(road.curvature)
    starts = np.flatnonzero((bend[1:] > 1 / 600.0) & (bend[:-1] <= 1 / 600.0))
    for n, i in enumerate(starts):
        start = float(road.s[i])
        if first + 60 < start - 110 < last:
            turns = "left" if road.curvature[min(i + 60, len(road.s) - 1)] > 0 else "right"
            path = f"/World/Furniture/SignCurve{n}"
            image = f"sign_curve_{turns}.png"
            add_sign(stage, path, road, start - 110.0, -7.3, image, True, materials, condition)


def add_forest(stage: Usd.Stage, road: ForestRoad, first: float, last: float, rng: np.random.Generator):
    """Plant conifers, a few broadleaf trees and shrubs at the edge, and grass on the verge."""
    # the order of the random numbers decides where every plant stands
    conifers = [f"Trees/{name}" for name in ("Douglas_Fir", "Eastern_Hemlock", "Colorado_Spruce", "White_Pine")]
    start, end = first - 60.0, min(last + 250.0, road.s[-1])
    bands = [
        scatter_band(road, rng, start, end, 14.0, 30.0, 0.034, power=1.3),
        scatter_band(road, rng, start, end, 30.0, 90.0, 0.017),
    ]
    x, y, z, _, lateral = (np.concatenate([band[i] for band in bands]) for i in range(5))
    n = len(x)
    which = rng.choice(len(conifers), n, p=[0.52, 0.24, 0.14, 0.10])
    height = np.array([38.0, 28.0, 24.0, 30.0])[which] * np.clip(rng.lognormal(0.0, 0.22, n), 0.55, 1.5)
    height = np.where(np.abs(lateral) < 17.0, height * 0.7, height)  # trees at the edge are younger
    places = np.stack([x, y, z - 0.35], 1)
    add_plants(stage, "/World/Veg/Conifers", conifers, places, height, which, rng.uniform(0, 2 * np.pi, n))

    broadleaf = [f"Trees/{name}" for name in ("Red_Maple", "Scarlet_Oak", "Red_Ash")]
    x, y, z, _, _ = scatter_band(road, rng, start, end, 10.5, 18.0, 0.006)
    n = len(x)
    height = rng.uniform(6.0, 13.0, n)
    which = rng.integers(0, len(broadleaf), n)
    places = np.stack([x, y, z - 0.2], 1)
    add_plants(stage, "/World/Veg/Broadleaf", broadleaf, places, height, which, rng.uniform(0, 2 * np.pi, n))

    shrubs = [f"Shrub/{name}" for name in ("Rhododendron", "Barberry", "Lupin")]
    x, y, z, _, _ = scatter_band(road, rng, start, end, 7.8, 28.0, 0.05, power=1.5)
    n = len(x)
    which = rng.integers(0, len(shrubs), n)
    height = np.array([1.6, 1.3, 0.9])[which] * rng.uniform(0.7, 1.5, n)
    places = np.stack([x, y, z - 0.05], 1)
    add_plants(stage, "/World/Veg/Shrubs", shrubs, places, height, which, rng.uniform(0, 2 * np.pi, n))

    grasses = [f"Shrub/{name}" for name in ("Grass_Short_A", "Grass_Short_B", "Grass_Short_C", "Switchgrass")]
    x, y, z, _, _ = scatter_band(road, rng, first - 20.0, min(last, road.s[-1]), 6.5, 11.0, 1.6, power=1.2)
    n = len(x)
    which = rng.choice(4, n, p=[0.35, 0.3, 0.3, 0.05])
    height = np.array([0.35, 0.3, 0.25, 0.8])[which] * rng.uniform(0.7, 1.4, n)
    places = np.stack([x, y, z - 0.02], 1)
    add_plants(stage, "/World/Veg/Grass", grasses, places, height, which, rng.uniform(0, 2 * np.pi, n))
