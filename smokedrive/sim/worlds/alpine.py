"""The snowy mountain pass."""

import numpy as np

from smokedrive.scenes.snow_road import AlpineRoad
from smokedrive.sim.snow.mountain_pass import add_roadside
from smokedrive.sim.snow.world import SnowWorld

EDGE = AlpineRoad.paved
NEAR_THE_EDGE = [EDGE + d for d in (0.0, 0.2, 0.4, 0.6, 0.85, 1.2, 1.7, 2.3, 2.9, 3.6)]


class World(SnowWorld):
    """The mountain pass, ready to render."""

    across = np.array([0.0, *NEAR_THE_EDGE, *np.arange(EDGE + 4.2, 20.1, 0.7), 22.0, 25.0, 28.0, 32.0, 36.0, 40.0])
    far_cell = 36.0
    rocky = True
    low_sun = (13.0, -38.0)

    def add_roadside(self):
        """Add guardrail, snow poles and signs."""
        add_roadside(self.stage, self.scene.road, self.materials)
