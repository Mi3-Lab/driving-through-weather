"""Flat surfaces with any number of corners, collected into one mesh per material."""

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from smokedrive.scenes.city_layout import Patch
from smokedrive.sim.usd import bind

SQUARE = ((0, 0), (1, 0), (1, 1), (0, 1))


class Polygons:
    """All surfaces that share one material, whose image repeats every `tile` metres."""

    def __init__(self, tile: float = 3.0):
        """Start without any surfaces."""
        self.tile = tile
        self.points, self.counts, self.st = [], [], []

    def add(self, corners: list, st: list | None = None):
        """Add one surface. Without `st`, the image lies flat on the ground or runs along the wall."""
        corners = [np.asarray(corner, float) for corner in corners]
        self.st += self._image_coordinates(corners) if st is None else list(st)
        self.points += corners
        self.counts.append(len(corners))

    def _image_coordinates(self, corners: list[np.ndarray]) -> list[tuple[float, float]]:
        """Find out which part of the image belongs to each corner."""
        first, second, last = corners[0], corners[1], corners[-1]
        normal = np.cross(second - first, last - first)
        if abs(normal[2]) > 0.7 * np.linalg.norm(normal) + 1e-12:
            return [(x / self.tile, y / self.tile) for x, y, _ in corners]
        along = (second - first)[:2]
        along = along / max(np.linalg.norm(along), 1e-9)
        shift = 0.37 * len(self.points)  # so that neighbouring walls do not look the same
        return [(((corner - first)[:2] @ along + shift) / self.tile, corner[2] / self.tile) for corner in corners]

    def add_wall(self, start: np.ndarray, end: np.ndarray, bottom: float, top: float):
        """Add an upright rectangle between two points on the ground."""
        self.add([(*start, bottom), (*end, bottom), (*end, top), (*start, top)])

    def add_flat(self, corners: list, z: float):
        """Add a level surface."""
        self.add([(*corner, z) for corner in corners])

    def add_patch(self, patch: Patch, z: float, st: list | None = None):
        """Add a rectangle on the ground."""
        self.add([(*corner, z) for corner in rectangle((patch.x, patch.y), patch.along, patch.length, patch.width)], st)

    def add_box(self, middle: tuple, along: tuple, length: float, width: float, bottom: float, top: float):
        """Add a box without its underside."""
        corners = rectangle(middle, along, length, width)
        for k in range(4):
            self.add_wall(corners[k], corners[(k + 1) % 4], bottom, top)
        self.add_flat(corners, top)

    def create(self, stage: Usd.Stage, path: str, material: UsdShade.Material):
        """Make a mesh of all surfaces."""
        if not self.counts:
            return
        points = np.asarray(self.points, np.float32)
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
        mesh.CreateFaceVertexCountsAttr().Set(Vt.IntArray(self.counts))
        mesh.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.arange(len(points), dtype=np.int32)))
        mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr().Set(True)
        mesh.CreateExtentAttr().Set([Gf.Vec3f(*points.min(0).tolist()), Gf.Vec3f(*points.max(0).tolist())])
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
        )
        st.Set(Vt.Vec2fArray.FromNumpy(np.asarray(self.st, np.float32)))
        bind(stage, path, material)


def rectangle(middle: tuple, along: tuple, length: float, width: float) -> list[np.ndarray]:
    """Get the corners of a rectangle, counterclockwise."""
    middle, along = np.asarray(middle, float), np.asarray(along, float)
    left = np.array([-along[1], along[0]])
    return [middle + along * length / 2 * a + left * width / 2 * b for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
