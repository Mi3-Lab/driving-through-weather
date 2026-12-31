"""The highway itself, its median and the land on both sides, all as strips that follow the road."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from pxr import Usd, UsdGeom, UsdShade

from smokedrive.scenes.highway_road import LANE_WIDTH, HighwayRoad
from smokedrive.sim.highway.materials import Materials
from smokedrive.sim.usd import add_boxes, create_mesh, grid_faces, grid_normals

ASPHALT_IMAGE_LENGTH = 87.78  # metres of road on one image
GROUND_TILE = 32.0

# ground next to the road and further away
GROUNDS = {
    "grassland": ("verge", "savanna"),
    "foothills": ("verge", "savanna"),
    "canyon": ("verge", "savanna"),
    "orchard": ("verge", "orchard"),
    "woodland": ("verge", "woodland"),
    "soundwall": ("greenbelt", "greenbelt"),
    "valley": ("verge", "savanna"),
    "desert": ("desert", "desert"),
}


@dataclass(frozen=True)
class Stretch:
    """The part of the road that is built: in detail from start to end, and coarsely on to the horizon."""

    start: float
    end: float
    horizon: float

    @classmethod
    def around(cls, road: HighwayRoad, first: float, last: float) -> "Stretch":
        """Build a bit more than the part between two places."""
        s_end = road.s[-1] - 2
        return cls(max(2.0, first - 140.0), min(last + 160.0, s_end), min(last + 1500.0, s_end))


def add_road(stage: Usd.Stage, road: HighwayRoad, stretch: Stretch, materials: Materials):
    """Add the pavement, the median and the land."""
    s = np.concatenate([np.arange(stretch.start, stretch.end, 2.0), np.arange(stretch.end, stretch.horizon + 0.1, 5.0)])
    section, edge = road.section, road.paved_edge
    lines = [road.first_line + k * LANE_WIDTH for k in range(section.lanes + 1)]
    across = np.array([section.median, *lines, edge])

    for name, side in (("Ours", -1.0), ("Other", 1.0)):

        def on_image(s: np.ndarray, lateral: np.ndarray, side: float = side) -> tuple:
            """Lay the image of the road along it, with the lane markings where they belong."""
            return (np.abs(lateral) - section.median) / (edge - section.median), -side * s / ASPHALT_IMAGE_LENGTH

        add_strip(stage, f"/World/Road/{name}", road, s, side * across, materials.road, on_image=on_image)
    if section.barrier:
        _add_barrier(stage, road, s, stretch, materials)

    near, far = (materials.ground(kind) for kind in GROUNDS[road.landscape_name])
    if not section.barrier:
        share = np.array([-1.0, -0.85, -0.65, -0.42, -0.2, 0.0, 0.2, 0.42, 0.65, 0.85, 1.0])
        kind = {"woodland": "savanna", "desert": "desert"}.get(road.landscape_name, "verge")
        add_strip(stage, "/World/Terrain/Median", road, s, share * section.median, materials.ground(kind))
    verge = [0.95, 1.6, 2.5, 3.6, 5.0, 6.5, 8.0, 10.0, 12.0, 14.0, 16.5]
    for name, side in (("Left", 1.0), ("Right", -1.0)):
        width = road.usable_width(side) - edge
        land = [verge[-1]]
        while land[-1] < width:
            land.append(min(land[-1] * 1.22 + 2.0, width))
        parts = (("Gravel", [0.0, 0.45, 0.95], materials.ground("gravel")), ("Verge", verge, near), ("Land", land, far))
        for part, distances, material in parts:
            add_strip(stage, f"/World/Terrain/{part}{name}", road, s, side * (edge + np.array(distances)), material)


def _add_barrier(stage: Usd.Stage, road: HighwayRoad, s: np.ndarray, stretch: Stretch, materials: Materials):
    """Add the concrete barrier between the two directions, with reflectors on top."""
    half = road.section.median
    raised = road.centre_line(s)[2][:, None] + 0.004
    add_strip(stage, "/World/Road/BarrierBase", road, s, [-half, 0.0, half], materials.barrier, height=raised, tile=8.0)
    foot, middle = 0.075 * 1.07 / 0.81, 0.33 * 1.07 / 0.81
    right = [(-0.30, 0.0), (-0.30, foot), (-0.175, middle), (-0.08, 1.07)]
    profile = [*right, *((-x, z) for x, z in reversed(right))]
    # a long barrier gets only every second point
    add_profile(stage, "/World/Road/Barrier", road, s[::2] if len(s) > 800 else s, 0.0, profile, materials.barrier)
    at = np.arange(np.ceil(stretch.start / 12.2) * 12.2, stretch.end, 12.2)
    x, y, z, heading = road.pose(at)
    positions = np.stack([x, y, z + 1.10], 1)
    add_boxes(stage, "/World/Road/Reflectors", materials.reflector, positions, (0.02, 0.10, 0.06), heading)


def add_strip(
    stage: Usd.Stage,
    path: str,
    road: HighwayRoad,
    s: np.ndarray,
    laterals: list | np.ndarray,
    material: UsdShade.Material,
    height: np.ndarray | None = None,
    tile: float = GROUND_TILE,
    on_image: Callable | None = None,
) -> UsdGeom.Mesh:
    """Add a surface that follows the road, on the ground unless a height is given.

    Its image is laid over it from above, repeated every `tile` metres, unless on_image tells where each point is on it.
    """
    laterals = np.asarray(laterals, float)
    if on_image is None:
        laterals = np.sort(laterals)  # a mirrored strip would turn its bumps inside out
    along, across = np.meshgrid(s, laterals, indexing="ij")
    x, y, _, _ = road.pose(along, across)
    z = road.ground_height(along, across) if height is None else np.broadcast_to(height, along.shape)
    points = np.stack([x, y, z], -1)
    normals = grid_normals(points)
    st = np.stack(on_image(along, across) if on_image else (x / tile, y / tile), -1)
    faces = grid_faces(*along.shape)
    return create_mesh(
        stage, path, points.reshape(-1, 3), faces, material, st=st.reshape(-1, 2), normals=normals.reshape(-1, 3)
    )


def add_profile(
    stage: Usd.Stage,
    path: str,
    road: HighwayRoad,
    s: np.ndarray,
    lateral: float,
    profile: list[tuple[float, float]],
    material: UsdShade.Material,
    height: np.ndarray | None = None,
    tile: float = 8.0,
    side: float = 1.0,
) -> UsdGeom.Mesh:
    """Pull an outline, given as (sideways, up), along the road."""
    outline = np.asarray(profile, float)
    base = road.centre_line(s)[2] if height is None else height
    x, y, _, _ = road.pose(s[:, None], lateral + side * outline[None, :, 0])
    points = np.stack([x, y, base[:, None] + outline[None, :, 1]], -1)
    around = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(outline, axis=0).T))])
    st = np.stack(np.broadcast_arrays(s[:, None] / tile, 1.0 - around[None] / tile), -1)
    faces = grid_faces(len(s), len(outline))
    return create_mesh(stage, path, points.reshape(-1, 3), faces, material, st=st.reshape(-1, 2))
