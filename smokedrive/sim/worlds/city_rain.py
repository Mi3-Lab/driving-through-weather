"""The city street, dry or in rain."""

import numpy as np

from smokedrive.sim.rain.buildings import settle_parked_cars
from smokedrive.sim.rain.city import add_city_street
from smokedrive.sim.rain.materials import Materials
from smokedrive.sim.rain.world import RainWorld


class World(RainWorld):
    """The city street, ready to render."""

    def build(self, first: float, last: float, materials: Materials, rng: np.random.Generator):
        """Build the street and the town around it."""
        self.parked, lenses = add_city_street(self.stage, self.scene.road, first, last, materials, self.condition, rng)
        self.static_lamps += lenses

    def settle(self):
        """Put the parked cars down."""
        for _ in range(12):
            self.app.update()
        settle_parked_cars(self.stage, self.parked)
