"""What the renderer needs from a world."""

import math
from collections.abc import Callable

import numpy as np
import omni.usd
from isaacsim import SimulationApp
from pxr import Gf, Usd, UsdGeom, UsdLux

from smokedrive.scenes.light import Light
from smokedrive.sim.daylight import Daylight
from smokedrive.sim.highway.materials import image
from smokedrive.sim.render_settings import set_renderer
from smokedrive.sim.road_users import RoadUsers
from smokedrive.sim.usd import to_gf
from smokedrive.sim.vehicle import Car


class World:
    """A USD stage with a road and everything around it. Each kind of road has its own subclass.

    lamps   lamps of the world that the weather has to know, such as street lamps, as plain dictionaries for the driver
            process
    """

    stage: Usd.Stage
    daylight: Daylight
    render_passes = 4  # rendered frames per simulation step; more passes give a cleaner image
    lamp_brightness = {}  # brightness of the vehicles' lamps by kind, 1.0 if not given
    lamps: list[dict] = []

    def finish(self, road_users: RoadUsers):
        """Do what has to wait until the vehicles and cameras are there."""

    def adjust_exposure(self, look: Callable[[int], np.ndarray]):
        """Choose the exposure after the first step; look(n) renders n more times and returns the front image."""

    def animate(self, t: float, car: Car):
        """Move whatever moves by itself, before the image of this moment is rendered."""


def new_stage(app: SimulationApp, updates: int = 5) -> Usd.Stage:
    """Start an empty stage with z up, metres as units and /World as its root, after giving Isaac Sim some updates."""
    context = omni.usd.get_context()
    context.new_stage()
    for _ in range(updates):
        app.update()
    stage = context.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    return stage


def fixed_exposure(film_iso: float = 100.0):
    """Turn off automatic exposure: the camera model in smoke/camera.py, which weather/ also uses, does that."""
    set_renderer(
        {
            "rendermode": "RaytracedLighting",
            "post/histogram/enabled": False,
            "post/tonemap/filmIso": film_iso,
        }
    )


def add_sky_and_sun(stage: Usd.Stage, light: Light, sun_direction: float, sky_turned_by: float):
    """Add a sky image and the sun. Directions are in degrees, 0 is east and 90 is north."""
    sky = UsdLux.DomeLight.Define(stage, "/World/Sky")
    sky.CreateIntensityAttr(light.sky_brightness)
    sky.CreateTextureFileAttr(str(image(f"sky_{light.sky}.hdr")))
    sky.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
    sky.CreateColorAttr(Gf.Vec3f(1.0))
    UsdGeom.Xformable(sky).AddRotateZOp().Set(sky_turned_by)

    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(light.sky_brightness * light.sun_brightness)
    sun.CreateAngleAttr(light.sun_size)
    sun.CreateColorAttr(Gf.Vec3f(*light.sun_colour))
    aim_sun(sun, sun_direction, light.sun_height)


def aim_sun(sun: UsdLux.DistantLight, direction: float, height: float):
    """Turn the sun so that it shines from a direction (0 is east, 90 is north) and a height, both in degrees."""
    across, up = math.radians(direction), math.radians(height)
    to_sun = np.array([math.cos(up) * math.cos(across), math.cos(up) * math.sin(across), math.sin(up)])
    matrix = np.eye(4)  # lights shine along their -z axis
    matrix[:3, 0] = np.array([-math.sin(across), math.cos(across), 0.0])
    matrix[:3, 1] = np.cross(to_sun, matrix[:3, 0])
    matrix[:3, 2] = to_sun
    UsdGeom.Xformable(sun).MakeMatrixXform().Set(to_gf(matrix))
