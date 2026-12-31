"""Plants and rocks from NVIDIA's asset server, and the colours they get in this country."""

import math

import numpy as np
from pxr import Usd, UsdGeom, UsdShade

from smokedrive.scenes.open_country_road import OpenRoad
from smokedrive.sim.usd import NVIDIA_ASSETS, reference_models, scatter

VEGETATION = f"{NVIDIA_ASSETS}/Assets/Vegetation"


def scatter_points(
    road: OpenRoad,
    rng: np.random.Generator,
    n: int,
    start: float,
    end: float,
    strips: list[tuple[float, float, int]],
    power: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Get points between two distances along the road, in strips beside it.

    strips   from and to which offset from the centre line, and on which side: 1 left, -1 right, 0 both
    power    above 1, points crowd towards the near edge of their strip
    """
    s = rng.uniform(start, end, n)
    k = rng.integers(0, len(strips), n)
    low, high, side = (np.array([strip[j] for strip in strips], float)[k] for j in range(3))
    side = np.where(side == 0, rng.choice([-1.0, 1.0], n), side)
    lateral = side * (low + (high - low) * rng.random(n) ** power)
    x, y, _, _ = road.pose(s, lateral)
    return x, y


def plant(
    stage: Usd.Stage,
    road: OpenRoad,
    name: str,
    models: list[str],
    heights: list[float],
    x: np.ndarray,
    y: np.ndarray,
    sizes: np.ndarray,
    seed: int,
):
    """Stand copies of some plant or rock models on the ground, turned at random."""
    UsdGeom.Xform.Define(stage, "/World/Roadside")
    root = f"/World/Roadside/{name}"
    UsdGeom.PointInstancer.Define(stage, root)
    paths = reference_models(stage, root, [f"{VEGETATION}/{model}" for model in models], heights)
    rng = np.random.default_rng(seed)
    n = len(x)
    positions = np.stack([x, y, road.ground_z(x, y) - 0.04], 1)
    which = rng.integers(0, len(paths), n)
    scatter(stage, root, paths, which, positions, np.asarray(sizes), rng.uniform(0, 2 * math.pi, n))


def plant_shaders(stage: Usd.Stage):
    """Get all shaders of the plants and rocks with their names in small letters."""
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Roadside")):
        if prim.GetTypeName() == "Shader":
            yield str(prim.GetPath()), UsdShade.Shader(prim)
