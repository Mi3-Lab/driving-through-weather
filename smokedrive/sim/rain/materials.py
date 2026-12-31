"""Materials of the rain scenes. Wet surfaces are smoother, so that sky, lamps and cars mirror in them."""

from pathlib import Path

from pxr import Usd, UsdShade

from smokedrive.paths import assets
from smokedrive.sim.usd import pbr_material
from smokedrive.weather.rain_conditions import RainCondition

# ground by name: image, roughness when dry and when wet, specular level
GROUND = {
    "floor": ("forest_floor", 0.9, 0.85, 0.2),
    "grass": ("grass", 0.9, 0.8, 0.2),
    "gravel": ("gravel", 0.9, 0.45, 0.4),
    "lot": ("lot", 0.85, 0.20, 0.5),
    "walk": ("sidewalk", 0.85, 0.22, 0.5),
    "concrete": ("concrete", 0.85, 0.16, 0.5),
    "cross_street": ("lot", 0.85, 0.17, 0.5),
}


def texture(name: str) -> str:
    """Find an image in assets/rain."""
    path: Path = assets() / "rain" / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing, see docs/SETUP.md")
    return str(path)


def material(stage: Usd.Stage, name: str, **inputs) -> UsdShade.Material:
    """Make a material under /World/Looks."""
    return pbr_material(stage, f"/World/Looks/{name}", raw=(), **inputs)


def glowing(stage: Usd.Stage, name: str, colour: tuple, brightness: float) -> UsdShade.Material:
    """Make a material that shines."""
    return material(
        stage,
        name,
        diffuse_color_constant=(0.02, 0.02, 0.02),
        enable_emission=True,
        emissive_color=colour,
        emissive_intensity=float(brightness),
        reflection_roughness_constant=0.3,
    )


class Materials:
    """Makes each material of road, ground and furniture when it is first needed."""

    def __init__(self, stage: Usd.Stage, road: str, condition: RainCondition):
        """Remember the road, "forest" or "city", and the condition."""
        self.stage, self.road, self.wet = stage, road, condition.wet
        self.state = "rain" if condition.wet else "dry"
        self.ground = "wet" if condition.wet else "dry"
        self.made = {}

    def __getitem__(self, name: str) -> UsdShade.Material:
        """Get a material by its name."""
        if name not in self.made:
            self.made[name] = self._make(name)
        return self.made[name]

    def _make(self, name: str) -> UsdShade.Material:
        """Create a material."""
        if name == "road":
            return self._road()
        if name in GROUND:
            return self._ground(name)
        return self._plain(name)

    def _road(self) -> UsdShade.Material:
        """Create the material of the road, with its images of colour, roughness and unevenness."""
        image = f"road_{self.road}_{self.state}"
        return material(
            self.stage,
            "Road",
            diffuse_texture=texture(f"{image}_albedo.png"),
            reflectionroughness_texture=texture(f"{image}_rough.png"),
            reflection_roughness_texture_influence=1.0,
            normalmap_texture=texture(f"{image}_normal.png"),
            bump_factor=1.6,
            specular_level=0.5,
            metallic_constant=0.0,
        )

    def _ground(self, name: str) -> UsdShade.Material:
        """Create the material of a ground beside the road."""
        image, dry_roughness, wet_roughness, specular = GROUND[name]
        return material(
            self.stage,
            name,
            diffuse_texture=texture(f"{image}_{self.ground}.png"),
            reflection_roughness_constant=wet_roughness if self.wet else dry_roughness,
            specular_level=specular,
        )

    def _plain(self, name: str) -> UsdShade.Material:
        """Create one of the materials of rails, poles, posts and roofs."""
        wet, stage = self.wet, self.stage
        if name == "steel":
            return material(
                stage,
                name,
                diffuse_color_constant=(0.46, 0.47, 0.48),
                metallic_constant=0.85,
                reflection_roughness_constant=0.28 if wet else 0.45,
            )
        if name == "dark":
            return material(
                stage,
                name,
                diffuse_color_constant=(0.035, 0.04, 0.04),
                metallic_constant=0.3,
                reflection_roughness_constant=0.3 if wet else 0.5,
            )
        if name == "white":
            return material(
                stage,
                name,
                diffuse_color_constant=(0.62, 0.62, 0.60),
                reflection_roughness_constant=0.2 if wet else 0.6,
            )
        if name == "wood":
            return material(
                stage,
                name,
                diffuse_texture=texture("pole_wood.png"),
                reflection_roughness_constant=0.5 if wet else 0.85,
                albedo_brightness=0.7 if wet else 1.0,
            )
        if name == "roof":
            return material(
                stage,
                name,
                diffuse_color_constant=(0.07, 0.07, 0.075),
                reflection_roughness_constant=0.3 if wet else 0.8,
            )
        raise KeyError(name)
