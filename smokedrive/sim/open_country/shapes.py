"""Meshes that follow the road, and simple solids."""

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from smokedrive.scenes.open_country_road import OpenRoad
from smokedrive.sim.usd import bind, create_mesh, grid_faces


def add_ribbon(
    stage: Usd.Stage,
    path: str,
    material: UsdShade.Material,
    road: OpenRoad,
    s: np.ndarray,
    laterals: np.ndarray,
    lift: float = 0.0,
    on_ground: bool = False,
    along: float = 24.0,
    across: np.ndarray | None = None,
    tile: float | None = None,
    bumps: float = 1.6,
):
    """Add a mesh whose rows lie at distances `s` along the road and whose columns at offsets from the centre line.

    on_ground   whether it follows the terrain, with smooth normals, instead of the grade of the road
    along       length in metres of the image that is laid along the road
    across      where in the image each column lies; by default from 0 to 1
    tile        if given, the image is laid from above with this size instead
    bumps       size in metres of the image of the bumps, which is always laid from above
    """
    add_ribbons(stage, path, material, [_ribbon(road, s, laterals, lift, on_ground, along, across, tile, bumps)])


def add_dashes(
    stage: Usd.Stage,
    path: str,
    material: UsdShade.Material,
    road: OpenRoad,
    lateral: float,
    start: float,
    end: float,
    half: float = 0.075,
):
    """Add a dashed line: 3 m of paint every 12 m."""
    dashes = [
        _ribbon(road, np.linspace(a, a + 3.0, 4), np.array([lateral - half, lateral + half]), 0.015, along=2.0)
        for a in np.arange(start, end - 3.0, 12.0)
    ]
    add_ribbons(stage, path, material, dashes)


def add_ribbons(stage: Usd.Stage, path: str, material: UsdShade.Material, ribbons: list):
    """Make one mesh of several ribbons."""
    offsets = np.cumsum([0, *(len(ribbon[0]) for ribbon in ribbons[:-1])])
    points, _, st, st1, normals = (np.concatenate(part) for part in zip(*ribbons))
    faces = np.concatenate([ribbon[1] + offset for ribbon, offset in zip(ribbons, offsets)])
    mesh = create_mesh(stage, path, points, faces, material, st, normals)
    second = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st1", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    second.Set(Vt.Vec2fArray.FromNumpy(np.asarray(st1, np.float32)))


def _ribbon(
    road: OpenRoad,
    s: np.ndarray,
    laterals: np.ndarray,
    lift: float = 0.0,
    on_ground: bool = False,
    along: float = 24.0,
    across: np.ndarray | None = None,
    tile: float | None = None,
    bumps: float = 1.6,
) -> tuple:
    """Get points, faces, both image coordinates and normals of a ribbon."""
    s, laterals = np.asarray(s, float), np.asarray(laterals, float)
    x, y, z, heading = road.centre_line(s)
    X = x[:, None] - np.sin(heading)[:, None] * laterals[None]
    Y = y[:, None] + np.cos(heading)[:, None] * laterals[None]
    Z = road.ground_z(X, Y) + lift if on_ground else (z[:, None] + lift) * np.ones_like(X)
    points = np.stack([X, Y, Z], -1)
    u = (laterals - laterals[0]) / (laterals[-1] - laterals[0]) if across is None else across
    st = np.stack([u[None] * np.ones_like(X), (s[:, None] / along) * np.ones_like(X)], -1)
    if tile:
        st = np.stack([X / tile, Y / tile], -1)
    st1 = np.stack([X / bumps, Y / bumps], -1)
    faces = grid_faces(len(s), len(laterals))
    if on_ground:
        normals = np.cross(np.gradient(points, axis=0), np.gradient(points, axis=1))
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-9
    else:
        normals = np.tile(np.float32([0, 0, 1]), (X.size, 1))
    return points.reshape(-1, 3), faces, st.reshape(-1, 2), st1.reshape(-1, 2), normals.reshape(-1, 3)


def add_prism(stage: Usd.Stage, path: str, material: UsdShade.Material, footprint: np.ndarray, height: float):
    """Add a solid over four corners (x, y, z of its bottom, counterclockwise seen from above)."""
    bottom = np.asarray(footprint, float)
    top = bottom + np.array([0, 0, height])
    faces = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)]
    st = np.concatenate([bottom[:, :2], top[:, :2] + height]) / 3.0
    create_mesh(stage, path, np.concatenate([bottom, top]), faces, material, st)


def add_post(stage: Usd.Stage, path: str, material: UsdShade.Material, x: float, y: float, z: tuple, half: float):
    """Add a square post from height z[0] to z[1]."""
    corners = [(x - half, y - half), (x + half, y - half), (x + half, y + half), (x - half, y + half)]
    add_prism(stage, path, material, [(a, b, z[0]) for a, b in corners], z[1] - z[0])


def add_model_part(
    stage: Usd.Stage, path: str, material: UsdShade.Material, size: tuple, offset: tuple, round_: bool = False
) -> Sdf.Path:
    """Add a box, or an upright cylinder, that can be copied many times. `size` is along x, y and z."""
    part = UsdGeom.Xform.Define(stage, path)
    if round_:
        solid = UsdGeom.Cylinder.Define(stage, f"{path}/Solid")
        solid.CreateRadiusAttr(0.5)
        solid.CreateHeightAttr(1.0)
        solid.CreateAxisAttr("Z")
    else:
        solid = UsdGeom.Cube.Define(stage, f"{path}/Solid")
        solid.CreateSizeAttr(1.0)
    solid.AddTranslateOp().Set(Gf.Vec3d(*offset))
    solid.AddScaleOp().Set(Gf.Vec3f(*size))
    bind(stage, f"{path}/Solid", material)
    return part.GetPath()
