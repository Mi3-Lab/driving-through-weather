"""The country road, in dry land or in a savanna with oaks."""

import numpy as np
from isaacsim import SimulationApp

from smokedrive.config import RunConfig
from smokedrive.scenes.country import CountryScene
from smokedrive.scenes.light import LIGHTS
from smokedrive.sim.country.obstacles import add_obstacles
from smokedrive.sim.country.roadside import Planter, add_roadside
from smokedrive.sim.country.surface import CountryMaterials, add_surface
from smokedrive.sim.daylight import Daylight
from smokedrive.sim.worlds import base

SUN_DIRECTION, SKY_TURNED_BY = 45.0, 45.0  # degrees


class World(base.World):
    """One stretch of country road, ready to render."""

    def __init__(self, app: SimulationApp, scene: CountryScene, config: RunConfig):
        """Build the stage of a scene."""
        self.stage = base.new_stage(app)
        light, road = LIGHTS[scene.script.light], scene.road
        base.add_sky_and_sun(self.stage, light, SUN_DIRECTION, SKY_TURNED_BY)

        dry = scene.script.light == "country_low_sun"
        rng = np.random.default_rng(1000 + scene.script.number)  # puts every plant where it is in the dataset
        materials = CountryMaterials(self.stage, dry)
        add_surface(self.stage, road, materials)
        add_roadside(self.stage, road, materials, scene.script.signs)
        Planter(self.stage, road, dry, rng)
        add_obstacles(self.stage, road, scene.obstacles, materials, rng)
        for _ in range(20):
            app.update()
        base.fixed_exposure(light.film_iso)
        # Smoke makes the light orange, whatever colour the sun had before.
        sun_colour = light.sun_colour if config.condition == "clear" else (1.0, 1.0, 1.0)
        self.daylight = Daylight(self.stage, sky_dimming=0.65, sun_colour=sun_colour)
