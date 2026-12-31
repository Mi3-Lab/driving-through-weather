"""Materials of the city, made from the images in assets/city."""

from pathlib import Path

from pxr import Usd, UsdShade

from smokedrive.paths import assets
from smokedrive.sim.usd import pbr_material


def image(name: str) -> Path:
    """Find one of our own images or skies."""
    return assets() / "city" / "images" / name


def surface_images(name: str) -> dict[str, Path]:
    """Find the images of a surface: its colour, roughness and bumps."""
    files = {}
    for key, kind in (
        ("diffuse_texture", "diff"),
        ("reflectionroughness_texture", "rough"),
        ("normalmap_texture", "nor_gl"),
    ):
        found = sorted((assets() / "city" / "textures" / name).glob(f"{name}_{kind}.*"))
        if not found:
            raise FileNotFoundError(f"assets/city/textures/{name} has no {kind} image")
        files[key] = found[0]
    return files


class Materials:
    """All materials of the city."""

    def __init__(self, stage: Usd.Stage):
        """Make all materials."""
        self.stage = stage
        self.road = self.surface("Road", "asphalt_04", bump=2.0, albedo_brightness=0.45, specular_level=0.35)
        self.repair = self.surface("Repair", "asphalt_02", bump=1.2, albedo_brightness=0.6)
        self.sidewalk = self.surface("Sidewalk", "concrete_pavement")
        self.kerb = self.surface("Kerb", "concrete_floor_03", albedo_brightness=0.9)
        self.gutter = self.surface("Gutter", "concrete_floor_03", albedo_brightness=0.62)
        self.concrete = self.surface("Concrete", "concrete_wall_006", albedo_brightness=0.8)
        self.walls = [
            self.surface(f"Wall{k}", name)
            for k, name in enumerate(("red_brick_03", "plastered_wall_04", "worn_brick_wall"))
        ]
        self.soil = self.surface("Soil", "brown_mud_leaves_01", bump=1.5, albedo_brightness=0.7)
        self.roof = self.plain("Roof", (0.06, 0.06, 0.065), 0.85)
        self.interior = self.plain("Interior", (0.022, 0.02, 0.018), 0.9)
        self.steel = self.plain("Steel", (0.42, 0.43, 0.44), 0.42, metallic_constant=0.9)
        self.paint = self.worn("Paint", "paint_white", 0.55, threshold=0.35)
        self.stain = self.worn("Stain", "stain", 0.35, threshold=0.22)
        self.stop_sign = self.make(
            "StopSign", diffuse_texture=image("sign_stop.png"), reflection_roughness_constant=0.35
        )
        self.sign_back = self.plain("SignBack", (0.3, 0.31, 0.32), 0.6)
        self.orange = self.plain("Orange", (0.95, 0.20, 0.025), 0.7)
        self.white = self.plain("White", (0.9, 0.9, 0.86), 0.7)
        self.dark = self.plain("Dark", (0.05, 0.05, 0.05), 0.7)

    def make(self, name: str, **inputs) -> UsdShade.Material:
        """Make a material. Its images are read the way they were for the dataset."""
        return pbr_material(self.stage, f"/World/Looks/{name}", raw=(), **inputs)

    def surface(self, name: str, images: str, bump: float = 1.0, **inputs) -> UsdShade.Material:
        """Make a material from the images of a surface."""
        inputs = {"specular_level": 0.5, "metallic_constant": 0.0, **inputs}
        return self.make(
            name, **surface_images(images), reflection_roughness_texture_influence=1.0, bump_factor=bump, **inputs
        )

    def plain(self, name: str, colour: tuple, roughness: float, **inputs) -> UsdShade.Material:
        """Make a material with one colour."""
        return self.make(name, diffuse_color_constant=colour, reflection_roughness_constant=roughness, **inputs)

    def worn(self, name: str, file: str, roughness: float, threshold: float) -> UsdShade.Material:
        """Make a material with holes, for worn paint and stains."""
        return self.make(
            name,
            diffuse_texture=image(f"{file}.png"),
            enable_opacity=True,
            enable_opacity_texture=True,
            opacity_texture=image(f"{file}_opacity.png"),
            opacity_threshold=threshold,
            reflection_roughness_constant=roughness,
        )
