"""Materials of the desert interstate and the farm road. Their images are in assets/desert and assets/valley."""

from collections.abc import Callable

from pxr import Gf, Usd, UsdShade

from smokedrive.paths import assets
from smokedrive.sim.usd import COLOR, FLOAT, NORMAL, tiled_image

# image or colour, roughness, how metallic it is
MATERIALS = {
    "ground": ("ground_albedo", 0.95, 0.0),
    "gravel": ("ground_albedo", 0.95, 0.0),
    "furrows": ("furrows", 0.95, 0.0),
    "paint_white": ("paint_white", 0.55, 0.0),
    "paint_yellow": ("paint_yellow", 0.55, 0.0),
    "white": ((0.8, 0.8, 0.78), 0.6, 0.0),
    "steel": ((0.42, 0.43, 0.44), 0.45, 0.8),
    "aluminium": ((0.5, 0.5, 0.5), 0.5, 0.6),
    "black": ((0.02, 0.02, 0.02), 0.6, 0.0),
    "concrete": ("concrete", 0.9, 0.0),
    "wood": ("wood", 0.9, 0.0),
    "metal_grey": ("corrugated_grey", 0.45, 0.5),
    "metal_red": ("corrugated_red", 0.55, 0.3),
    "stucco": ("stucco", 0.9, 0.0),
    "water": ((0.015, 0.022, 0.02), 0.06, 0.0),
    "mountain": ("mountain", 0.95, 0.0),
}
BUMPY = ("ground", "gravel", "furrows")  # with the small bumps of the ground
GRAVEL_TINT = 0.8


class Materials:
    """Makes each material when it is first needed."""

    def __init__(self, stage: Usd.Stage, family: str):
        """Remember where the images are."""
        self.stage, self.folder = stage, assets() / family
        self.made = {}

    def __getitem__(self, name: str) -> UsdShade.Material:
        """Get a material by its name."""
        if name not in self.made:
            colour, roughness, metallic = MATERIALS[name]
            self.made[name] = self.make(
                name,
                colour,
                roughness,
                metallic=metallic,
                normal="ground_normal" if name in BUMPY else None,
                tint=GRAVEL_TINT if name == "gravel" else 1.0,
            )[0]
        return self.made[name]

    def make(
        self,
        name: str,
        colour: tuple | str,
        roughness: float | str,
        metallic: float = 0.0,
        normal: str | None = None,
        tint: float = 1.0,
        glow: str | None = None,
    ) -> tuple[UsdShade.Material, Callable | None]:
        """Make a material. Colour, roughness and bumps are numbers or names of images.

        glow   None, "colour" or "image": whether the material can shine, in one colour or with its own image. Then a
               function is returned too, which sets how much red, green and blue it gives off; at first none.
        """
        path = f"/World/Looks/{name}"
        material = UsdShade.Material.Define(self.stage, path)
        shader = UsdShade.Shader.Define(self.stage, f"{path}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        if isinstance(colour, str):
            texture = tiled_image(
                self.stage, f"{path}/Albedo", self.folder / f"{colour}.png", "st", "sRGB", (tint, tint, tint, 1.0)
            )
            shader.CreateInput("diffuseColor", COLOR).ConnectToSource(texture.ConnectableAPI(), "rgb")
        else:
            shader.CreateInput("diffuseColor", COLOR).Set(Gf.Vec3f(*(float(c) * tint for c in colour)))
        if isinstance(roughness, str):
            texture = tiled_image(self.stage, f"{path}/Rough", self.folder / f"{roughness}.png", "st", "raw")
            shader.CreateInput("roughness", FLOAT).ConnectToSource(texture.ConnectableAPI(), "r")
        else:
            shader.CreateInput("roughness", FLOAT).Set(float(roughness))
        shader.CreateInput("metallic", FLOAT).Set(float(metallic))
        if normal:
            texture = tiled_image(
                self.stage, f"{path}/Normal", self.folder / f"{normal}.png", "st1", "raw", (2, 2, 2, 1), (-1, -1, -1, 0)
            )
            shader.CreateInput("normal", NORMAL).ConnectToSource(texture.ConnectableAPI(), "rgb")
        shine = None
        if glow == "image":
            texture = tiled_image(self.stage, f"{path}/Glow", self.folder / f"{colour}.png", "st", "sRGB", (0, 0, 0, 1))
            shader.CreateInput("emissiveColor", COLOR).ConnectToSource(texture.ConnectableAPI(), "rgb")
            scale = texture.GetInput("scale")

            def shine(r: float, g: float, b: float):
                """Set how brightly the image shines."""
                scale.Set(Gf.Vec4f(float(r), float(g), float(b), 1.0))

        elif glow == "colour":
            emissive = shader.CreateInput("emissiveColor", COLOR)
            emissive.Set(Gf.Vec3f(0, 0, 0))

            def shine(r: float, g: float, b: float):
                """Set the colour of the light."""
                emissive.Set(Gf.Vec3f(float(r), float(g), float(b)))

        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return material, shine
