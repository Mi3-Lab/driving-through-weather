"""Sun and sky, dimmed and reddened by the smoke above the car."""

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdLux

from smokedrive.config import MAX_DIMMING


class Daylight:
    """The lights /World/Sun and /World/Sky of a stage."""

    def __init__(
        self,
        stage: Usd.Stage,
        sky_dimming: float = 0.85,
        reddening: float = 1.0,
        sun_colour: tuple[float, float, float] = (1.0, 1.0, 1.0),
        sun_dimming: float = 0.70,
    ):
        """Remember how bright sun and sky are without smoke.

        sky_dimming   share of the sky's light that thick smoke takes away
        reddening     how much the smoke colours the light, 0..1
        sun_colour    colour of the sun without smoke
        sun_dimming   share of the sun's light that thick smoke takes away
        """
        self.sky_dimming, self.reddening, self.sun_colour = sky_dimming, reddening, sun_colour
        self.sun_dimming = sun_dimming
        self.sun = UsdLux.DistantLight(stage.GetPrimAtPath("/World/Sun"))
        self.sky = UsdLux.DomeLight(stage.GetPrimAtPath("/World/Sky"))
        self.sun_brightness = self.sun.GetIntensityAttr().Get()
        self.sky_brightness = self.sky.GetIntensityAttr().Get()
        self.sun_angle = self.sun.GetAngleAttr().Get() or 0.53
        shines = UsdGeom.Xformable(self.sun).ComputeLocalToWorldTransform(0).TransformDir(Gf.Vec3d(0, 0, -1))
        self.sun_direction = -np.array(shines) / np.linalg.norm(shines)

    def set(self, sunlight: float, spread: float):
        """Dim the sun and sky, given the share of sunlight left and how much the sun is widened (0 to 1)."""
        dimmed = float(np.clip((1.0 - sunlight) / MAX_DIMMING, 0.0, 1.0))
        red = dimmed * self.reddening
        r, g, b = self.sun_colour
        self.sun.GetIntensityAttr().Set(self.sun_brightness * (1.0 - self.sun_dimming * dimmed))
        self.sun.GetColorAttr().Set(Gf.Vec3f(r, g * (1.0 - 0.45 * red), b * (1.0 - 0.72 * red)))
        self.sun.GetAngleAttr().Set(float(self.sun_angle + (120.0 - self.sun_angle) * dimmed * spread))
        self.sky.GetIntensityAttr().Set(self.sky_brightness * (1.0 - self.sky_dimming * dimmed))
        self.sky.GetColorAttr().Set(Gf.Vec3f(1.0, 1.0 - 0.38 * red, 1.0 - 0.62 * red))
