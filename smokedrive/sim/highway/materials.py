"""Materials of the highway world, made from the images in assets/highway."""

from pathlib import Path

from pxr import Usd, UsdShade

from smokedrive.paths import assets
from smokedrive.scenes.highway import HighwayScene
from smokedrive.sim.usd import pbr_material


def image(name: str) -> Path:
    """Find one of the highway images."""
    return assets() / "highway" / name


class Materials:
    """All materials of one highway scene. Each kind of ground is only made when it is used."""

    def __init__(self, stage: Usd.Stage, scene: HighwayScene):
        """Make the materials that every highway needs."""
        self.stage = stage
        landscape = scene.script.landscape
        # A low sun makes the ground in our images too bright, so it is dimmed.
        low_sun = scene.script.light.startswith("golden") and not scene.script.bright_ground
        self.ground_brightness = 0.78 if low_sun else 1.0
        self.grounds = {}

        asphalt = {"soundwall": "urban", "valley": "wide"}.get(landscape, "rural")
        self.road = self.make(
            "Road",
            diffuse_texture=image(f"road_{asphalt}_albedo.png"),
            reflectionroughness_texture=image(f"road_{asphalt}_rough.png"),
            reflection_roughness_texture_influence=1.0,
            normalmap_texture=image(f"road_{asphalt}_normal.png"),
            bump_factor=1.4,
            specular_level=0.5,
            metallic_constant=0.0,
        )
        self.barrier = self.textured("Barrier", "concrete_barrier_albedo.png", 0.85, specular_level=0.4)
        self.bridge = self.textured(
            "Bridge",
            "concrete_bridge_albedo.png",
            0.85,
            specular_level=0.4,
            project_uvw=True,
            world_or_object=True,
            texture_scale=(0.125, 0.125),
        )
        self.wall = self.textured(
            "SoundWall",
            "soundwall_albedo.png",
            0.9,
            normalmap_texture=image("soundwall_normal.png"),
            bump_factor=1.2,
            specular_level=0.3,
        )
        self.steel = self.textured("Steel", "steel_galv.png", 0.42, metallic_constant=0.75)
        self.wood = self.textured("Wood", "post_wood.png", 0.85)
        self.wall_cap = self.plain("WallCap", (0.33, 0.31, 0.27), 0.85)
        self.fence_post = self.plain("FencePost", (0.05, 0.11, 0.06), 0.6)
        self.white = self.plain("White", (0.62, 0.62, 0.60), 0.55)
        self.sign_back = self.plain("SignBack", (0.36, 0.37, 0.37), 0.5, metallic_constant=0.6)
        self.reflector = self.plain("Reflector", (0.7, 0.68, 0.6), 0.3)

    def make(self, name: str, **inputs) -> UsdShade.Material:
        """Make a material."""
        return pbr_material(self.stage, f"/World/Looks/{name}", **inputs)

    def textured(self, name: str, file: str, roughness: float, **inputs) -> UsdShade.Material:
        """Make a material from one of the highway images."""
        return self.make(name, diffuse_texture=image(file), reflection_roughness_constant=roughness, **inputs)

    def plain(self, name: str, colour: tuple, roughness: float, **inputs) -> UsdShade.Material:
        """Make a material with one colour."""
        return self.make(name, diffuse_color_constant=colour, reflection_roughness_constant=roughness, **inputs)

    def ground(self, kind: str) -> UsdShade.Material:
        """Get the material for grass, soil or gravel."""
        if kind not in self.grounds:
            self.grounds[kind] = self.textured(
                f"Ground_{kind}",
                f"ground_{kind}_albedo.png",
                0.92,
                normalmap_texture=image(f"ground_{kind}_normal.png"),
                bump_factor=1.0,
                specular_level=0.3,
                albedo_brightness=self.ground_brightness,
            )
        return self.grounds[kind]
