"""Sun and sky under fog or dust, which scatter the sunlight."""

import numpy as np
from pxr import Gf, Usd

from smokedrive.sim.daylight import Daylight

DUST_SKY = 5.0  # under the dust wall the sky light takes over from the sun


class OpenDaylight(Daylight):
    """The lights /World/Sun and /World/Sky of a stage in open country, which fog or dust dim, not smoke."""

    def __init__(self, stage: Usd.Stage, medium: str | None, night: bool):
        """Remember how bright sun and sky are in clear air."""
        super().__init__(stage)
        self.medium = None if night else medium

    def set(self, sunlight: float, spread: float):
        """Dim the sun, and make the sky brighter and browner or whiter, given the share of sunlight left."""
        if not self.medium:
            return
        dimmed = float(np.clip(1.0 - sunlight, 0.0, 1.0))
        self.sun.GetIntensityAttr().Set(self.sun_brightness * (1.0 - dimmed))
        if self.medium == "fog":  # scattered into diffuse light without a change of colour
            self.sky.GetIntensityAttr().Set(self.sky_brightness * (1.0 + 2.2 * dimmed))
            self.sky.GetColorAttr().Set(Gf.Vec3f(0.62 + 0.33 * dimmed, 0.78 + 0.18 * dimmed, 1.0 - 0.02 * dimmed))
        else:  # the sun turns red and the sky tan
            self.sun.GetColorAttr().Set(Gf.Vec3f(1.0, 0.96 - 0.40 * dimmed, 0.90 - 0.62 * dimmed))
            self.sky.GetIntensityAttr().Set(self.sky_brightness * (1.0 + (DUST_SKY - 1.0) * dimmed))
            self.sky.GetColorAttr().Set(Gf.Vec3f(0.62 + 0.36 * dimmed, 0.78 - 0.02 * dimmed, 1.0 - 0.46 * dimmed))
