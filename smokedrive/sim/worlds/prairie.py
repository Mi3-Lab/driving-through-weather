"""The snowy highway through farmland."""

import numpy as np

from smokedrive.scenes.snow_road import PrairieRoad
from smokedrive.sim.snow.farmland import add_roadside
from smokedrive.sim.snow.world import SnowWorld

EDGE = PrairieRoad.paved
NEAR_THE_EDGE = [EDGE + d for d in (-0.6, 0.0, 0.3, 0.55, 0.85, 1.3, 1.9, 2.6, 3.3)]
FURTHER_OUT = [10.5, 12.0, 13.5, 15.0, 17.0, 19.5, 22.0, 26.0, 30.0, 35.0, 40.0]


class World(SnowWorld):
    """The highway, ready to render."""

    across = np.array([0.0, *NEAR_THE_EDGE, *FURTHER_OUT])
    far_cell = 120.0
    low_sun = (7.5, 14.0)

    def add_roadside(self):
        """Add fences, power line, farms and signs."""
        add_roadside(self.stage, self.scene.road, self.materials)
