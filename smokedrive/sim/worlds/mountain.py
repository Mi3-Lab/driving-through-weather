"""The mountain road: opens the prepared stage and dresses it with textures, plants, rocks and road wear.

The stage itself (terrain, road, guardrails, 45,000 trees) is one of the assets.
"""

import math

import numpy as np
import omni.usd
from isaacsim import SimulationApp
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from smokedrive.config import RunConfig
from smokedrive.paths import assets
from smokedrive.scenes.mountain import MountainScene
from smokedrive.scenes.mountain_road import MountainRoad
from smokedrive.sim.daylight import Daylight
from smokedrive.sim.usd import (
    NVIDIA_ASSETS,
    Strips,
    bind,
    bind_from_above,
    library_material,
    reference_models,
    scatter,
    texture_material,
    tone_library_plants,
)
from smokedrive.sim.worlds import base

VEGETATION = f"{NVIDIA_ASSETS}/Assets/Vegetation"
SKY_IMAGE = f"{NVIDIA_ASSETS}/Assets/Skies/Cloudy/kloofendal_48d_partly_cloudy_4k.hdr"
SKY_BRIGHTNESS, SUN_BRIGHTNESS = 4000.0, 1600.0

ROCKS = [f"{VEGETATION}/Rocks/rock_small_{k:02d}.usda" for k in (1, 3, 5, 7, 9, 11)]
GRASSES = {
    "Prairie_Dropseed": 0.55,
    "Switchgrass": 0.9,
    "Grass_Short_A": 0.35,
    "Grass_Short_B": 0.35,
    "Fountain_Grass_Short": 0.6,
}
SHRUBS = {"Juniper": 1.2, "Yew": 1.1}

# In the dataset videos these two trees are hidden, because their branches hang into our lane.
TREES_IN_OUR_LANE = ((-627.10, 859.61), (-631.84, 859.23))

USUAL_DURATION = 45.0  # seconds


class World(base.World):
    """The mountain road, ready to render."""

    def __init__(self, app: SimulationApp, scene: MountainScene, config: RunConfig):
        """Open the stage and add plants, rocks and textures."""
        context = omni.usd.get_context()
        context.open_stage(str(assets() / "mountain" / "mountain_us50.usd"))
        for _ in range(20):
            app.update()
        self.stage = context.get_stage()
        self.road = scene.road
        # Only the stretch that can be seen during a run is dressed. It may be longer than the road. Plants are spread
        # at random over all of it, so another length would move every plant. Shorter runs therefore keep the usual one.
        first = scene.ego_start - 40.0
        last = scene.ego_start + scene.start_speed * max(config.duration, USUAL_DURATION) + 180.0
        self.dress(first, last, thin_forest=config.look == "paper")
        base.fixed_exposure()
        self.daylight = Daylight(self.stage)

    def dress(self, first: float, last: float, thin_forest: bool):
        """Add everything that makes the road look real."""
        stage, road = self.stage, self.road
        paint_road(stage)
        on_road = max(first, float(road.s[0])), min(last, float(road.s[-1]))
        add_road_wear(stage, road, *on_road)
        bind_from_above(
            stage, "/World/Terrain", texture_material(stage, "/World/Dressing/Rock", "rock.png", 0.22), 13.0
        )
        add_roadside(stage, road, first, last)  # not cut to the road: that would move every plant
        add_rock_groups(stage, road, *on_road)
        mix_tree_species(stage, road)
        vary_tree_sizes(stage, thin_forest)
        if not thin_forest:
            hide_trees(stage, TREES_IN_OUR_LANE)
        tone_library_plants(stage, "/World/Trees", "/World/Roadside")

        sky = UsdLux.DomeLight(stage.GetPrimAtPath("/World/Sky"))
        sky.GetTextureFileAttr().Set(SKY_IMAGE)
        sky.GetIntensityAttr().Set(SKY_BRIGHTNESS)
        UsdLux.DistantLight(stage.GetPrimAtPath("/World/Sun")).GetIntensityAttr().Set(SUN_BRIGHTNESS)


# ---- road ----


def paint_road(stage: Usd.Stage):
    """Add asphalt, lane markings, gravel and steel."""
    asphalt = texture_material(stage, "/World/Dressing/Asphalt", "aerial_asphalt_01_diff_4k.jpg", 0.18)
    bind_from_above(stage, "/World/Road/Asphalt", asphalt, 30.0)
    for colour, lines in (("yellow", ("CenterL", "CenterR")), ("white", ("EdgeL", "EdgeR"))):
        paint = texture_material(stage, f"/World/Dressing/Paint_{colour}", f"paint_{colour}_worn.png")
        for line in lines:
            bind_from_above(stage, f"/World/Road/{line}", paint, 2.0)
    gravel = library_material(
        stage, "/World/Dressing/Gravel", "Soil_Rocky", 1.5, albedo_brightness=0.5, albedo_desaturation=0.4
    )
    for side in ("ShoulderL", "ShoulderR"):
        bind(stage, f"/World/Road/{side}", gravel)
    steel = UsdShade.Shader(stage.GetPrimAtPath("/World/Looks/Steel/Shader"))
    steel.GetInput("roughness").Set(0.55)
    steel.GetInput("diffuseColor").Set(Gf.Vec3f(0.52, 0.53, 0.53))


def add_road_wear(stage: Usd.Stage, road: MountainRoad, first: float, last: float, seed: int = 714):
    """Add patches of newer asphalt in the lanes and strips of dirt along the edges."""
    rng = np.random.default_rng(seed)

    def ribbon(s: np.ndarray, inner: np.ndarray, outer: np.ndarray, height: float) -> list[np.ndarray]:
        """Get both sides of a ribbon that follows the road."""
        points = []
        for lateral in (inner, outer):
            x, y, _, _ = road.pose(s, lateral)
            points.append(np.stack([x, y, road.centre_line(s)[2] + height], 1))
        return points

    patches = Strips()
    for _ in range(int((last - first) * 0.035)):
        start = rng.uniform(first, last - 3.0)
        length = rng.uniform(1.1, 2.8)
        middle = rng.choice([-1.0, 1.0]) * rng.uniform(0.85, road.lane_width - 0.85)
        width = rng.uniform(0.35, 0.8) * np.array([0.15, 0.65, 0.94, 1.0, 0.9, 0.62, 0.15]) * rng.uniform(0.85, 1.15, 7)
        patches.add(*ribbon(np.linspace(start, start + length, 7), middle - width / 2, middle + width / 2, 0.036))
    patches.create(stage, "/World/Road/Patches")
    newer = texture_material(stage, "/World/Dressing/Patch", "asphalt_02_diff_2k.jpg", 0.22)
    bind_from_above(stage, "/World/Road/Patches", newer, 3.0)

    dirt = Strips()
    s = np.arange(first, last, 1.0)
    inner = road.lane_width + 0.36 + 0.08 * np.sin(s * 0.16) + 0.04 * np.sin(s * 0.57)
    for side in (-1.0, 1.0):
        dirt.add(*ribbon(s, side * inner, side * (road.lane_width + 0.62), 0.034))
    dirt.create(stage, "/World/Road/EdgeDirt")
    soil = library_material(
        stage, "/World/Dressing/EdgeDirt", "Soil_Rocky", 1.5, albedo_brightness=0.35, albedo_desaturation=0.5
    )
    bind(stage, "/World/Road/EdgeDirt", soil)


# ---- plants and rocks ----


def add_roadside(stage: Usd.Stage, road: MountainRoad, first: float, last: float, seed: int = 3):
    """Add grass, shrubs and rocks on both sides, more of them close to the road."""
    rng = np.random.default_rng(seed)
    grass = [f"{VEGETATION}/Shrub/{name}.usd" for name in GRASSES]
    shrubs = [f"{VEGETATION}/Shrub/{name}.usd" for name in SHRUBS]
    small = [0.35] * len(ROCKS)
    # name, models, heights in m, number per metre and side, distance from the lane edge, scale
    groups = (
        ("Grass", grass, list(GRASSES.values()), 5.0, (2.8, 20.0), (0.6, 1.5)),
        ("Shrubs", shrubs, list(SHRUBS.values()), 0.3, (4.0, 20.0), (0.6, 1.4)),
        ("Rocks", ROCKS, small, 0.8, (2.7, 14.0), (0.4, 2.0)),
        ("Boulders", ROCKS, small, 0.06, (4.0, 18.0), (2.5, 5.0)),
    )
    for name, urls, heights, density, (near, far), scale in groups:
        near, far = near + road.lane_width, far + road.lane_width
        n = int(density * (last - first) * 2)
        s = rng.uniform(first, last, n)
        side = rng.choice([-1.0, 1.0], n)
        lateral = side * (near + (far - near) * rng.random(n) ** 1.6)
        x, y, _, _ = road.pose(s, lateral)
        which = rng.integers(0, len(urls), n)
        path = f"/World/Roadside/{name}"
        UsdGeom.PointInstancer.Define(stage, path)
        models = reference_models(stage, path, urls, heights)
        positions = np.stack([x, y, road.terrain_z(x, y) - 0.03], 1)
        scatter(stage, path, models, which, positions, rng.uniform(*scale, n), rng.uniform(0, 2 * math.pi, n))


def add_rock_groups(stage: Usd.Stage, road: MountainRoad, first: float, last: float, seed: int = 82):
    """Add groups of five larger, half-buried rocks on the slopes."""
    rng = np.random.default_rng(seed)
    groups = max(1, int((last - first) * 0.10))
    n = groups * 5
    s = np.clip(np.repeat(rng.uniform(first, last, groups), 5) + rng.normal(0, 3.0, n), first, last)
    side = np.repeat(rng.choice([-1.0, 1.0], groups), 5)
    x, y, _, _ = road.pose(s, side * rng.uniform(road.lane_width + 6.0, road.lane_width + 19.0, n))
    positions = np.stack([x, y, road.terrain_z(x, y) - 0.15], 1)
    sizes = rng.uniform(0.55, 1.9, n)
    which = rng.integers(0, len(ROCKS), n)
    path = "/World/Roadside/SlopeRocks"
    UsdGeom.PointInstancer.Define(stage, path)
    models = reference_models(stage, path, ROCKS, [1.0] * len(ROCKS))
    scatter(stage, path, models, which, positions, sizes, rng.uniform(0, 2 * math.pi, n))


def mix_tree_species(stage: Usd.Stage, road: MountainRoad, seed: int = 5, min_distance: float = 18.0):
    """Turn 40 % of the trees into two other conifers, but none that are close to the road."""
    trees = UsdGeom.PointInstancer(stage.GetPrimAtPath("/World/Trees"))
    species = list(trees.GetPrototypesRel().GetTargets())
    urls = [f"{VEGETATION}/Trees/{name}.usd" for name in ("White_Pine", "Eastern_Hemlock")]
    extra = reference_models(stage, "/World/Trees/Extra", urls, [1.0, 1.0])
    trees.GetPrototypesRel().SetTargets(species + extra)

    rng = np.random.default_rng(seed)
    which = np.array(trees.GetProtoIndicesAttr().Get(), np.int32)
    positions = np.array(trees.GetPositionsAttr().Get(), np.float64)[:, :2]
    centre_line = road.xy[::2]
    distance = np.concatenate(
        [np.sqrt(((p[:, None] - centre_line[None]) ** 2).sum(-1)).min(1) for p in np.array_split(positions, 64)]
    )
    change = (rng.random(len(which)) < 0.4) & (distance > min_distance)
    which[change] = len(species) + rng.integers(0, len(extra), change.sum())
    trees.GetProtoIndicesAttr().Set(Vt.IntArray.FromNumpy(which))


def vary_tree_sizes(stage: Usd.Stage, thin_forest: bool, seed: int = 613):
    """Vary the size of the trees by about 12 %, and hide 18 % of them for the paper look."""
    trees = UsdGeom.PointInstancer(stage.GetPrimAtPath("/World/Trees"))
    scales = np.asarray(trees.GetScalesAttr().Get(), np.float32).copy()
    rng = np.random.default_rng(seed)
    scales[:, :2] *= rng.uniform(0.88, 1.12, (len(scales), 1))
    scales[:, 2] *= rng.uniform(0.88, 1.16, len(scales))
    trees.GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(scales))
    if thin_forest:
        hidden = np.flatnonzero(rng.random(len(scales)) < 0.18)
        trees.CreateInvisibleIdsAttr().Set(Vt.Int64Array.FromNumpy(hidden.astype(np.int64)))


def hide_trees(stage: Usd.Stage, positions: tuple):
    """Hide the trees closest to the given positions."""
    trees = UsdGeom.PointInstancer(stage.GetPrimAtPath("/World/Trees"))
    all_positions = np.asarray(trees.GetPositionsAttr().Get())[:, :2]
    hidden = [int(np.linalg.norm(all_positions - position, axis=1).argmin()) for position in positions]
    trees.CreateInvisibleIdsAttr().Set(Vt.Int64Array(hidden))
