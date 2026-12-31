"""Loads the 3D models in assets/city/models, or only some of the parts they consist of."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from smokedrive.paths import assets


class Model:
    """A 3D model and the bounding boxes of its parts."""

    def __init__(self, name: str):
        """Open and measure a model."""
        found = sorted((assets() / "city" / "models" / name).glob("*.usdc"))
        if not found:
            raise FileNotFoundError(f"assets/city/models/{name} has no .usdc file")
        self.name, self.file = name, found[0]
        source = Usd.Stage.Open(str(self.file))
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        self.parts = {}
        for part in source.GetDefaultPrim().GetChildren():
            if part.GetName().startswith("_") or not part.IsA(UsdGeom.Imageable):
                continue
            box = bounds.ComputeWorldBound(part).ComputeAlignedRange()
            if not box.IsEmpty():
                self.parts[part.GetName()] = np.array(box.GetMin()), np.array(box.GetMax())

    def size(self, keep: set[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Get the lowest and highest corner of some parts, or of the whole model."""
        boxes = [box for name, box in self.parts.items() if keep is None or name in keep]
        return np.min([low for low, _ in boxes], 0), np.max([high for _, high in boxes], 0)

    def load(self, stage: Usd.Stage, path: str, keep: set[str] | None = None, move: tuple = (0, 0, 0)) -> Sdf.Path:
        """Load the model, or only the parts in `keep`, and move it."""
        parent = UsdGeom.Xform.Define(stage, path)
        body = UsdGeom.Xform.Define(stage, f"{path}/Body")
        body.GetPrim().GetReferences().AddReference(str(self.file))
        body.AddTranslateOp().Set(Gf.Vec3d(*map(float, move)))
        for name in self.parts:
            if keep is not None and name not in keep:
                stage.OverridePrim(f"{path}/Body/{name}").SetActive(False)
        return parent.GetPath()

    def load_at_origin(self, stage: Usd.Stage, path: str, wanted: Callable = lambda name: True) -> Sdf.Path:
        """Load the parts with the wanted names so that they stand on the ground at the origin."""
        keep = {name for name in self.parts if wanted(name)}
        low, high = self.size(keep)
        return self.load(stage, path, keep, (-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, -low[2]))

    def image(self, pattern: str) -> Path:
        """Find one of the model's images."""
        return next((self.file.parent / "textures").glob(pattern))


def tint(stage: Usd.Stage, texture: str, colour: tuple[float, float, float]):
    """Multiply an image of a loaded model with a colour."""
    shader = UsdShade.Shader(stage.OverridePrim(texture))
    shader.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*colour, 1.0))
