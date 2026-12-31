"""The road surface and the snow around it, from the plough banks to the horizon."""

import numpy as np
from pxr import Sdf, Usd, UsdGeom, Vt

from smokedrive.scenes.snow_road import STRIP, SnowRoad
from smokedrive.sim.snow.materials import Materials
from smokedrive.sim.usd import create_mesh, grid_faces

# metres that one copy of an image covers
SNOW_TILE, SNOW_BUMPS_TILE, ROAD_TILE, ROCK_TILE = 28.0, 5.0, 192.0, 6.0
HORIZON = 9000.0
ROCK_BEGINS = 0.60  # steeper than this, the snow slides off: vertical part of the surface normal
SMOOTHED_OVER = 15  # metres of road over which the edge between rock and snow is evened out


def add_road(stage: Usd.Stage, road: SnowRoad, materials: Materials):
    """Add the pavement with whatever lies on it, as one image over the whole width."""
    half = road.paved + 0.1
    x, y, z, heading = road.centre_line(road.s)
    n = len(road.s)
    points, st = np.empty((2 * n, 3)), np.empty((2 * n, 2))
    points[0::2] = np.stack([x - np.sin(heading) * half, y + np.cos(heading) * half, z + 0.012], 1)
    points[1::2] = np.stack([x + np.sin(heading) * half, y - np.cos(heading) * half, z + 0.012], 1)
    rise = np.gradient(z, road.s)
    normals = np.stack([-rise * np.cos(heading), -rise * np.sin(heading), np.ones(n)], 1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    st[0::2] = np.stack([np.zeros(n), road.s / ROAD_TILE], 1)
    st[1::2] = np.stack([np.ones(n), road.s / ROAD_TILE], 1)
    a = 2 * np.arange(n - 1)
    faces = np.stack([a + 1, a + 3, a + 2, a], 1)
    create_mesh(stage, "/World/Road/Asphalt", points, faces, materials["road"], st, np.repeat(normals, 2, 0))


def add_ground(
    stage: Usd.Stage, road: SnowRoad, across: np.ndarray, far_cell: float, materials: Materials, rocky: bool
):
    """Add the ground in three parts that get coarser with the distance from the road.

    across     offsets on one side of the centre line at which the ground beside the road is computed
    far_cell   size in metres of the squares out to the horizon
    rocky      whether steep ground on the left is bare rock
    """
    _add_strip(stage, road, np.concatenate([-across[:0:-1], across]), materials, rocky)
    _add_grid(stage, road, materials)
    _add_horizon(stage, road, far_cell, materials)


def _add_strip(stage: Usd.Stage, road: SnowRoad, across: np.ndarray, materials: Materials, rocky: bool):
    """Add the ground close to the road, which follows its bends."""
    n, m = len(road.s), len(across)
    s, lateral = np.meshgrid(road.s, across, indexing="ij")
    x, y, _, heading = road.centre_line(road.s)
    x = x[:, None] - np.sin(heading)[:, None] * lateral
    y = y[:, None] + np.cos(heading)[:, None] * lateral
    surface = np.stack([x, y, road.ground_z(x, y, s, lateral)], -1)
    normals = _normals(surface)
    faces = grid_faces(n, m)
    points = surface.reshape(-1, 3)
    is_rock = np.zeros(len(faces), bool)
    if rocky:
        steep = normals[faces, 2].mean(1) < ROCK_BEGINS
        is_rock = steep & (lateral.ravel()[faces].mean(1) > road.paved + 3.0)
        is_rock = _most_nearby(is_rock.reshape(n - 1, m - 1)).ravel()
        st = np.stack([s.ravel(), points[:, 2]], 1) / ROCK_TILE
        create_mesh(stage, "/World/Terrain/StripRock", points, faces[is_rock], materials["rock"], st)
    snow = materials["snow"]
    mesh = create_mesh(
        stage, "/World/Terrain/StripSnow", points, faces[~is_rock], snow, points[:, :2] / SNOW_TILE, normals
    )
    second = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st1", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    second.Set(Vt.Vec2fArray.FromNumpy((points[:, :2] / SNOW_BUMPS_TILE).astype(np.float32)))


def _most_nearby(flags: np.ndarray) -> np.ndarray:
    """Let the neighbours along the road decide, so that the edge between two materials is not jagged."""
    half = SMOOTHED_OVER // 2
    total = np.cumsum(np.pad(flags.astype(float), ((half + 1, half), (0, 0)), mode="edge"), 0)
    return (total[SMOOTHED_OVER:] - total[:-SMOOTHED_OVER]) / SMOOTHED_OVER > 0.5


def _add_grid(stage: Usd.Stage, road: SnowRoad, materials: Materials):
    """Add the ground beyond that strip, from the stored heights."""
    x, y = np.meshgrid(road.grid_x, road.grid_y)
    z = np.where(road.from_road < STRIP - 1.0, road.terrain - 0.6, road.terrain)
    surface = np.stack([x, y, z], -1)
    faces = grid_faces(*z.shape)[:, ::-1]
    faces = faces[road.from_road.ravel()[faces].max(1) >= STRIP - 4.0]
    points = surface.reshape(-1, 3)
    st = points[:, :2] / SNOW_TILE
    create_mesh(stage, "/World/Terrain/GridSnow", points, faces, materials["far_snow"], st, _normals(surface))


def _add_horizon(stage: Usd.Stage, road: SnowRoad, cell: float, materials: Materials):
    """Add the mountains or fields out to the horizon."""
    middle = (road.xy.min(0) + road.xy.max(0)) / 2
    along_x, along_y = (np.arange(c - HORIZON, c + HORIZON + cell, cell) for c in middle)
    x, y = np.meshgrid(along_x, along_y)
    inside = (x > road.grid_x[0] + cell) & (x < road.grid_x[-1] - cell)
    inside &= (y > road.grid_y[0] + cell) & (y < road.grid_y[-1] - cell)
    z = road.land_to_horizon(along_x, along_y)
    surface = np.stack([x, y, np.where(inside, z - 8.0, z)], -1)
    faces = grid_faces(*z.shape)[:, ::-1]
    faces = faces[~inside.ravel()[faces].all(1)]
    points = surface.reshape(-1, 3)
    st = points[:, :2] / 400.0
    create_mesh(stage, "/World/Terrain/FarSnow", points, faces, materials["far_snow"], st, _normals(surface))


def _normals(surface: np.ndarray) -> np.ndarray:
    """Get the upward normals at the points of a surface (rows, columns, 3), as a list."""
    normals = np.cross(np.gradient(surface, axis=0), np.gradient(surface, axis=1))
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-12
    normals[normals[..., 2] < 0] *= -1
    return normals.reshape(-1, 3)
