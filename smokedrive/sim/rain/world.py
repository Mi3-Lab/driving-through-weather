"""What both rain worlds have in common: sky, exposure, lamps and wet clothes."""

import carb
import numpy as np
from isaacsim import SimulationApp
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade

from smokedrive.config import RunConfig
from smokedrive.scenes.rain import RainScene
from smokedrive.sim.daylight import Daylight
from smokedrive.sim.night import add_our_low_beams, linear_images, reshape_lamps, write_beam_file
from smokedrive.sim.rain.materials import Materials, texture
from smokedrive.sim.rain.plants import tone_down
from smokedrive.sim.render_settings import set_renderer
from smokedrive.sim.road_users import RoadUsers
from smokedrive.sim.usd import FLOAT
from smokedrive.sim.worlds import base
from smokedrive.weather.rain_conditions import HEADLIGHTS_OF_RAIN

SEEDS = {"forest": 20261207, "city": 20261208}  # of everything that is placed at random

# the lamps of the others at night: radiance x area for tail, brake, hazard and beacon. For headlights the radiance of
# ours, times (0.07 m / 0.05 m) squared because their lamps are smaller, and 0.8 of that
NIGHT_LAMPS = {"tail": 14.0, "brake": 90.0, "hazard": 150.0, "red": 400.0, "head": 5.0e4 * (0.07 / 0.05) ** 2 * 0.8}
OUR_BEAM = 5.0e4  # radiance of each of our low beams at night

# our headlights by day and dusk, four lamps on each side: name, brightness, cone, softness, tilt, turn
CONES = (
    ("", 8.0e5, 20.0, 0.8, -87.0, 0.0),
    ("L", 3.0e5, 20.0, 0.8, -87.0, 22.0),
    ("R", 3.0e5, 20.0, 0.8, -87.0, -22.0),
    ("Fill", 1.0e5, 42.0, 0.6, -84.0, 0.0),
)


class RainWorld(base.World):
    """A road in rain or on a dry day, ready to render. Each of the two roads has its own subclass."""

    def __init__(self, app: SimulationApp, scene: RainScene, config: RunConfig):
        """Build the stage of a scene."""
        self.stage = base.new_stage(app)
        self.app, self.scene, self.condition = app, scene, scene.weather_condition
        self.beam_file = config.path("low_beam.ies")
        self.add_sky_and_sun()
        road = scene.road
        first = float(max(scene.built[0], 0.0))
        last = float(min(scene.built[1], road.s[-1]))
        rng = np.random.default_rng(SEEDS[road.name])
        self.static_lamps = []  # x, y, z and radius of the lamps that stand along the road
        self.build(first, last, Materials(self.stage, road.name, self.condition), rng)
        for _ in range(30):
            app.update()
        self.settle()
        tone_down(self.stage, self.condition.wet)
        for _ in range(10):
            app.update()
        self.choose_render_settings()
        self.daylight = Daylight(self.stage)
        k = 0.25 if not self.condition.dim else (0.5 if self.condition.night else 1.0)
        self.lamp_brightness = dict.fromkeys(NIGHT_LAMPS, k)

    def build(self, first: float, last: float, materials: Materials, rng: np.random.Generator):
        """Build road and surroundings from `first` to `last`."""
        raise NotImplementedError

    def settle(self):
        """Do what needs the models to be loaded."""

    def choose_render_settings(self):
        """Fix the exposure and switch on reflections, sampled lighting and, at dusk, glare around lamps."""
        base.fixed_exposure(100.0 * self.condition.sensitivity)
        settings = {
            "reflections/enabled": True,
            "reflections/maxRoughness": 0.75,
            "reflections/maxReflectionBounces": 2,
            "indirectDiffuse/enabled": True,
            "ambientOcclusion/enabled": True,
            "directLighting/sampledLighting/enabled": True,
            "directLighting/sampledLighting/samplesPerPixel": 4,
            "shadows/enabled": True,
        }
        if self.condition.night:
            # linear images; the weather adds glare to real lamps only and applies the tone curve of the camera
            linear_images(100.0 * self.condition.sensitivity)
            settings["post/lensFlares/enabled"] = False
            settings["raytracing/globalVolumetricEffects/enabled"] = False
        elif self.condition.dim:
            settings["post/lensFlares/enabled"] = True
            settings["post/lensFlares/flareScale"] = 0.045
            settings["post/lensFlares/cutoffPoint"] = carb.Float3(1.6, 1.6, 1.6)
            settings["post/lensFlares/cutoffFuzziness"] = 0.5
            settings["post/lensFlares/haloFlareWeight"] = 0.0
            settings["post/lensFlares/anisoFlareWeight"] = 0.0
        set_renderer(settings)

    def add_sky_and_sun(self):
        """Add the sky image. The sun is behind the clouds and gives no light of its own."""
        sky = UsdLux.DomeLight.Define(self.stage, "/World/Sky")
        sky.CreateIntensityAttr(float(self.condition.sky_brightness))
        sky.CreateTextureFileAttr(texture(f"sky_{self.condition.sky}.hdr"))
        sky.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
        sky.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
        sun = UsdLux.DistantLight.Define(self.stage, "/World/Sun")
        sun.CreateIntensityAttr(0.0)
        sun.CreateAngleAttr(6.0)
        sun.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.90))
        UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(52, 0, 235))

    def finish(self, road_users: RoadUsers):
        """Switch on our headlights, give the others their night lamps and wet the clothes of people."""
        condition = self.condition
        if condition.night:
            write_beam_file(self.beam_file)
            add_our_low_beams(self.stage, OUR_BEAM * condition.our_headlights, self.beam_file, HEADLIGHTS_OF_RAIN)
        elif condition.our_headlights > 0:
            self.add_cone_headlights(condition.our_headlights)
        if condition.night:
            self.lamps = reshape_lamps(self.stage, road_users, NIGHT_LAMPS, self.beam_file)
            self.lamps += [
                {"role": None, "name": "street", "position": [x, y, z], "radius": r} for x, y, z, r in self.static_lamps
            ]
        if condition.wet:
            wet_clothes(self.stage)

    def add_cone_headlights(self, brightness: float):
        """Make headlights of several cones of light, which reach far down the road and fill in close to the car."""
        for k, position in enumerate(HEADLIGHTS_OF_RAIN):
            for tag, strength, cone, softness, tilt, turn in CONES:
                lamp = UsdLux.SphereLight.Define(self.stage, f"/World/Ego/Head{tag}{k}")
                lamp.CreateRadiusAttr(0.07)
                lamp.CreateColorAttr(Gf.Vec3f(1.0, 0.95, 0.86))
                lamp.CreateIntensityAttr(strength * brightness)
                xform = UsdGeom.Xformable(lamp)
                xform.AddTranslateOp().Set(Gf.Vec3d(*position))
                xform.AddRotateZOp().Set(turn)
                xform.AddRotateYOp().Set(tilt)
                shaping = UsdLux.ShapingAPI.Apply(lamp.GetPrim())
                shaping.CreateShapingConeAngleAttr(cone)
                shaping.CreateShapingConeSoftnessAttr(softness)


def wet_clothes(stage: Usd.Stage):
    """Make the clothes of the people darker and shiny."""
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Shader" or not str(prim.GetPath()).startswith("/World/Actors/ped"):
            continue
        shader = UsdShade.Shader(prim)
        shader.CreateInput("albedo_brightness", FLOAT).Set(0.55)
        shader.CreateInput("reflection_roughness_constant", FLOAT).Set(0.28)
        shader.CreateInput("reflection_roughness_texture_influence", FLOAT).Set(0.0)
