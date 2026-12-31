"""Materials of the snow scenes."""

from pxr import Gf, Usd, UsdShade

from smokedrive.paths import assets
from smokedrive.sim.usd import COLOR, FLOAT, NORMAL, tiled_image

# colour, roughness and how metallic it is
PLAIN = {
    "steel": ((0.50, 0.51, 0.52), 0.42, 0.85),
    "zinc": ((0.62, 0.64, 0.66), 0.38, 0.9),
    "orange": ((0.85, 0.20, 0.03), 0.55, 0.0),
    "black": ((0.02, 0.02, 0.02), 0.6, 0.0),
    "white": ((0.75, 0.75, 0.73), 0.6, 0.0),
    "wood": ((0.105, 0.075, 0.052), 0.9, 0.0),
    "barn_red": ((0.24, 0.045, 0.035), 0.85, 0.0),
    "fence_wood": ((0.20, 0.13, 0.07), 0.9, 0.0),
    "house": ((0.62, 0.60, 0.55), 0.8, 0.0),
}


class Materials:
    """Makes each material when it is first needed."""

    def __init__(self, stage: Usd.Stage, road: str, cover: str):
        """Remember the road, "alpine" or "prairie", and what lies on it."""
        self.stage, self.road, self.cover = stage, road, cover
        self.made = {}

    def __getitem__(self, name: str) -> UsdShade.Material:
        """Get a material by its name."""
        if name not in self.made:
            self.made[name] = self._make(name)
        return self.made[name]

    def _make(self, name: str) -> UsdShade.Material:
        """Create a material."""
        path = f"/World/Looks/{name}"
        if name in PLAIN:
            colour, roughness, metallic = PLAIN[name]
            return surface(self.stage, path, colour, roughness, metallic=metallic)
        if name.startswith("sign_"):
            return surface(self.stage, path, f"{name}.png", 0.45)
        if name == "road":
            image = f"road_{self.road}_{self.cover}"
            return surface(self.stage, path, f"{image}_albedo.png", f"{image}_rough.png")
        if name == "rock":
            return surface(self.stage, path, "rock_albedo.png", 0.88)
        if name == "snow":
            return surface(self.stage, path, "snow_albedo.png", "snow_rough.png", normal="snow_normal.png")
        if name == "far_snow":  # the fine bumps would show as a dot pattern in the distance
            return surface(self.stage, path, "snow_albedo.png", 0.50)
        raise KeyError(name)


def surface(
    stage: Usd.Stage,
    path: str,
    colour: tuple | str,
    roughness: float | str,
    metallic: float = 0.0,
    normal: str | None = None,
) -> UsdShade.Material:
    """Make a material whose colour, roughness and bumps are numbers or images in assets/snow.

    An image of bumps, and the roughness that belongs to it, are laid over the mesh with its second coordinates "st1".
    """
    images = assets() / "snow"
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    if isinstance(colour, str):
        texture = tiled_image(stage, f"{path}/Albedo", images / colour, "st", "sRGB")
        shader.CreateInput("diffuseColor", COLOR).ConnectToSource(texture.ConnectableAPI(), "rgb")
    else:
        shader.CreateInput("diffuseColor", COLOR).Set(Gf.Vec3f(*colour))
    if isinstance(roughness, str):
        texture = tiled_image(stage, f"{path}/Rough", images / roughness, "st1" if normal else "st", "raw")
        shader.CreateInput("roughness", FLOAT).ConnectToSource(texture.ConnectableAPI(), "r")
    else:
        shader.CreateInput("roughness", FLOAT).Set(roughness)
    if normal:
        texture = tiled_image(stage, f"{path}/Normal", images / normal, "st1", "raw", (2, 2, 2, 1), (-1, -1, -1, 0))
        shader.CreateInput("normal", NORMAL).ConnectToSource(texture.ConnectableAPI(), "rgb")
    shader.CreateInput("metallic", FLOAT).Set(metallic)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material
