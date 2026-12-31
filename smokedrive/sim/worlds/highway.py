"""The highways: everything is generated, from the road to the trees."""

import math

import numpy as np
from isaacsim import SimulationApp
from pxr import Gf, UsdGeom, UsdLux

from smokedrive.config import STEP, RunConfig
from smokedrive.scenes.highway import HighwayScene
from smokedrive.scenes.light import LIGHTS
from smokedrive.sim.daylight import Daylight
from smokedrive.sim.highway.flames import Flames
from smokedrive.sim.highway.furniture import add_furniture
from smokedrive.sim.highway.materials import Materials
from smokedrive.sim.highway.plants import Planter
from smokedrive.sim.highway.road_surface import Stretch, add_road
from smokedrive.sim.render_settings import set_renderer
from smokedrive.sim.road_users import RoadUsers
from smokedrive.sim.vehicle import Car
from smokedrive.sim.vehicle_paint import correct_vehicle_paint
from smokedrive.sim.worlds import base
from smokedrive.smoke.levels import highway_level, wide_sun
from smokedrive.weather.night_light import HEADLIGHTS

# how much each colour of smoke reddens the daylight
REDDENING = {"amber": 0.55, "brown": 0.6, "orange": 0.9, "grey": 0.2, "dark": 0.35}


class World(base.World):
    """One highway, ready to render."""

    lamp_brightness = {"hazard": 0.15, "head": 0.15, "tail": 0.15, "brake": 0.15, "red": 0.6}

    def __init__(self, app: SimulationApp, scene: HighwayScene, config: RunConfig):
        """Build the stage of a scene."""
        self.stage = base.new_stage(app)
        self.scene, self.light = scene, LIGHTS[scene.script.light]
        self.add_sky()
        self.build(app)
        dark = scene.script.extra_light and config.condition == "smoke"
        self.set_up_renderer(film_iso=200.0 if dark else self.light.film_iso)
        self.daylight = self.make_daylight(config.condition)

    def build(self, app: SimulationApp):
        """Add the road and everything around it."""
        scene, road = self.scene, self.scene.road
        # One generator for everything, so that each plant and flame is where it is in the dataset.
        rng = np.random.default_rng(20261209 + scene.script.number)
        materials = Materials(self.stage, scene)
        last = scene.ego_start + scene.start_speed * scene.longest + 260.0
        stretch = Stretch.around(road, max(scene.ego_start - 60.0, 0.0), min(last, road.s[-1]))
        add_road(self.stage, road, stretch, materials)
        add_furniture(self.stage, scene, stretch, materials, rng)
        plants = Planter(self.stage, road, stretch, rng)
        for _ in range(40):
            app.update()
        plants.colour()
        for _ in range(10):
            app.update()
        self.flames = Flames(self.stage, scene, materials, rng) if scene.script.fire else None

    # ---- light ----

    def add_sky(self):
        """Add the sky image and a sun in the same direction as in the image."""
        ahead = self.scene.road.centre_line(self.scene.ego_start + 150.0)[3]
        direction = math.degrees(ahead) + self.scene.script.sun
        base.add_sky_and_sun(self.stage, self.light, direction, direction - self.light.sun_in_image)

    def make_daylight(self, condition: str) -> Daylight:
        """Decide how the smoke of this run changes the daylight."""
        script = self.scene.script
        if script.white_sun and condition in ("clear", "smoke"):
            dark = script.extra_light and condition == "smoke"
            return Daylight(self.stage, sky_dimming=0.4 if dark else 0.85)
        level = highway_level(condition, script.visibility)
        if condition == "clear":  # only the smoke of a fire, which may pass in front of the sun
            sky_dimming, reddening = 0.2, 0.15
        else:
            sky_dimming, reddening = 0.65 if wide_sun(level.sky_share) else 0.25, REDDENING[script.smoke_colour]
            if self.scene.night:
                sky_dimming = 0.85
        return Daylight(self.stage, sky_dimming, reddening, self.light.sun_colour)

    def set_up_renderer(self, film_iso: float):
        """Set the exposure and turn on what a sunny road needs: reflections, indirect light and soft leaf edges."""
        base.fixed_exposure(film_iso)
        set_renderer(
            {
                "reflections/enabled": True,
                "reflections/maxRoughness": 0.6,
                "indirectDiffuse/enabled": True,
                "ambientOcclusion/enabled": True,
                "directLighting/sampledLighting/enabled": True,
                "directLighting/sampledLighting/samplesPerPixel": 4,
                "shadows/enabled": True,
                "post/lensFlares/enabled": False,
                "raytracing/fractionalCutoutOpacity": True,
            }
        )

    # ---- vehicles and motion ----

    def finish(self, road_users: RoadUsers):
        """Correct the paint of the vehicles, and switch on our headlights at night."""
        correct_vehicle_paint(self.stage)
        if not self.scene.night:
            return
        for k, position in enumerate(HEADLIGHTS):
            lamp = UsdLux.SphereLight.Define(self.stage, f"/World/Ego/Headlight{k}")
            lamp.CreateRadiusAttr(0.07)
            lamp.CreateColorAttr(Gf.Vec3f(1.0, 0.95, 0.86))
            lamp.CreateIntensityAttr(3.0e6)
            xform = UsdGeom.Xformable(lamp)
            xform.AddTranslateOp().Set(Gf.Vec3d(*position))
            xform.AddRotateYOp().Set(-89.0)  # ahead and 1 degree down
            beam = UsdLux.ShapingAPI.Apply(lamp.GetPrim())
            beam.CreateShapingConeAngleAttr(60.0)
            beam.CreateShapingConeSoftnessAttr(1.0)
            beam.CreateShapingFocusAttr(8.0)

    def animate(self, t: float, car: Car):
        """Let the fire flicker."""
        if self.flames:
            self.flames.flicker(round(t / STEP))
