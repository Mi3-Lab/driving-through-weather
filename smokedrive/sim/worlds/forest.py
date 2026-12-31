"""The forest highway, dry or in rain."""

import numpy as np

from smokedrive.sim.rain.forest import add_forest_highway
from smokedrive.sim.rain.materials import Materials
from smokedrive.sim.rain.world import RainWorld


class World(RainWorld):
    """The forest highway, ready to render."""

    def build(self, first: float, last: float, materials: Materials, rng: np.random.Generator):
        """Build the highway and the forest."""
        add_forest_highway(self.stage, self.scene.road, first, last, materials, self.condition, rng)
