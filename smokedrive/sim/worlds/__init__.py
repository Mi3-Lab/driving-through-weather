"""The visible worlds. Each module builds the USD stage for one family of scenes and controls its daylight.

family (scenes.csv)   module here     the rest of its code, in sim/
mountain              mountain.py     none: it dresses the prepared stage in assets/
city                  city.py         city/
highway               highway.py      highway/
country               country.py      country/, which also uses parts of highway/ and city/
forest                forest.py       rain/
city_rain             city_rain.py    rain/
alpine                alpine.py       snow/, its own parts in snow/mountain_pass.py
prairie               prairie.py      snow/, its own parts in snow/farmland.py
desert                desert.py       open_country/
valley                valley.py       open_country/

base.py has what all worlds share. The folder country/ is for the country road of the smoke scenes; open_country/ is for
the desert interstate and the farm road of the weather scenes.
"""

import importlib

from isaacsim import SimulationApp

from smokedrive.config import RunConfig
from smokedrive.scenes.base import Scene
from smokedrive.sim.worlds.base import World


def open_world(app: SimulationApp, scene: Scene, config: RunConfig) -> World:
    """Build the world that a scene takes place in."""
    return importlib.import_module(f"smokedrive.sim.worlds.{scene.family}").World(app, scene, config)
