"""Things along the road that both snowy roads have: signs, rows of posts, bands such as wires, and trees."""

import numpy as np
from pxr import Usd, UsdGeom, UsdShade

from smokedrive.scenes.snow_road import SnowRoad
from smokedrive.sim.snow.materials import Materials
from smokedrive.sim.usd import NVIDIA_ASSETS, add_boxes, copy_shape, create_mesh, reference_models, scatter

TREES = {"Douglas_Fir": 30.0, "Colorado_Spruce": 22.0}  # height in metres of a tree of size 1


def every(road: SnowRoad, step: float, start: float, jitter: float = 0.0, seed: int = 0) -> np.ndarray:
    """Get distances along the whole road at regular steps, or up to `jitter` metres off."""
    s = np.arange(start, road.s[-1] - 5.0, step)
    return s + np.random.default_rng(seed).uniform(-jitter, jitter, len(s)) if jitter else s


def beside(road: SnowRoad, s: np.ndarray, lateral: float, height: float | np.ndarray) -> np.ndarray:
    """Get points at a height above the centre line, `lateral` metres to the left of it."""
    x, y, z, _ = road.pose(s, lateral)
    return np.stack([x, y, z + height], 1)


def on_snow(road: SnowRoad, s: np.ndarray, lateral: float, height: float) -> np.ndarray:
    """Get points at a height above the snow."""
    points = beside(road, s, lateral, 0.0)
    points[:, 2] = road.ground_z(points[:, 0], points[:, 1]) + height
    return points


def add_rods(stage: Usd.Stage, path: str, material: UsdShade.Material, positions: np.ndarray, size: tuple):
    """Add many upright rods of one size, given as (diameter, diameter, height)."""
    rod = UsdGeom.Cylinder.Define(stage, f"{path}/Proto")
    rod.CreateAxisAttr("Z")
    rod.CreateHeightAttr(1.0)
    rod.CreateRadiusAttr(0.5)
    copy_shape(stage, path, material, positions, size, 0.0)


def add_band(stage: Usd.Stage, path: str, material: UsdShade.Material, low: np.ndarray, high: np.ndarray):
    """Add a thin upright band between two lines, such as a wire or a board."""
    points = np.empty((2 * len(low), 3))
    points[0::2], points[1::2] = low, high
    a = 2 * np.arange(len(low) - 1)
    create_mesh(stage, path, points, np.stack([a, a + 2, a + 3, a + 1], 1), material)


def add_signs(
    stage: Usd.Stage,
    name: str,
    road: SnowRoad,
    s: np.ndarray,
    lateral: float,
    materials: Materials,
    size: tuple[float, float],
    bottom: float,
    image: str,
    diamond: bool = False,
):
    """Add signs of one kind on posts, for traffic in our direction."""
    width, height = size
    x, y, z, heading = road.pose(s, lateral)
    x, y = x - 0.04 * np.cos(heading), y - 0.04 * np.sin(heading)
    # offset to the left, height, and place in the image of each corner
    corners = ((0.5, 0.0, 0.0, 0.0), (-0.5, 0.0, 1.0, 0.0), (-0.5, 1.0, 1.0, 1.0), (0.5, 1.0, 0.0, 1.0))
    if diamond:
        corners = ((0.5, 0.5, 0.0, 0.5), (0.0, 0.0, 0.5, 0.0), (-0.5, 0.5, 1.0, 0.5), (0.0, 1.0, 0.5, 1.0))
    points, st = np.empty((4 * len(s), 3)), np.empty((4 * len(s), 2))
    for k, (left, up, u, v) in enumerate(corners):
        left, up = left * width, bottom + up * height
        points[k::4] = np.stack([x - np.sin(heading) * left, y + np.cos(heading) * left, z + up], 1)
        st[k::4] = u, v
    a = 4 * np.arange(len(s))
    create_mesh(stage, f"/World/Props/{name}", points, np.stack([a, a + 1, a + 2, a + 3], 1), materials[image], st)
    posts = beside(road, s, lateral, (bottom + height) / 2 - 0.3)
    length = bottom + height + 0.6
    add_boxes(stage, f"/World/Props/{name}Posts", materials["zinc"], posts, (0.06, 0.06, length), heading)


def add_trees(stage: Usd.Stage, road: SnowRoad):
    """Add the trees around the road."""
    urls = [f"{NVIDIA_ASSETS}/Assets/Vegetation/Trees/{name}.usd" for name in TREES]
    models = reference_models(stage, "/World/Trees", urls, [1.0] * len(TREES))
    which = road.trees[:, 5].astype(int) % len(models)
    heights = np.array(list(TREES.values()))[which] * road.trees[:, 4]
    scatter(stage, "/World/Trees", models, which, road.trees[:, :3], heights, road.trees[:, 3])
