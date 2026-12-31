"""What both snowy worlds have in common: light, exposure, and snow on trees and licence plates."""

import json
import math
from collections.abc import Callable

import numpy as np
from isaacsim import SimulationApp
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade

from smokedrive.config import RunConfig
from smokedrive.paths import assets
from smokedrive.scenes.snow import SnowScene
from smokedrive.sim.daylight import Daylight
from smokedrive.sim.render_settings import set_renderer
from smokedrive.sim.road_users import RoadUsers
from smokedrive.sim.snow.ground import add_ground, add_road
from smokedrive.sim.snow.materials import Materials
from smokedrive.sim.snow.roadside import add_trees
from smokedrive.sim.usd import shader_name, tone
from smokedrive.sim.worlds import base

SKY_BRIGHTNESS, SUN_BRIGHTNESS = 1000.0, 3000.0
SUN_TEMPERATURE = 4300.0  # kelvin, for the low sun
USUAL_SUN = (38.0, 70.0)

# The fixed exposure of a run: this share of the front image may be brighter than the wanted value (0..1).
BRIGHTEST, WANTED, CLOSE_ENOUGH = 0.08, 0.80, 0.03
LICENCE_PLATE = ("plate", "licen", "number", "nomer")  # parts of names in the vehicle models


class SnowWorld(base.World):
    """A snowy road, ready to render. Each of the two roads has its own subclass.

    across     offsets from the centre line at which the ground beside the road is computed
    far_cell   size in metres of the squares of the ground out to the horizon
    rocky      whether steep ground beside the road is bare rock
    low_sun    height of the low sun and its direction to the left of the road at the event, in degrees
    """

    across: np.ndarray
    far_cell: float
    rocky = False
    low_sun: tuple[float, float]

    def __init__(self, app: SimulationApp, scene: SnowScene, config: RunConfig):
        """Build the stage of a scene."""
        self.stage = base.new_stage(app, updates=20)
        self.scene, self.exposure_file = scene, config.path("exposure.json")
        self.materials = Materials(self.stage, scene.road.name, scene.surface.cover)
        add_ground(self.stage, scene.road, self.across, self.far_cell, self.materials, self.rocky)
        add_road(self.stage, scene.road, self.materials)
        self.add_roadside()
        add_trees(self.stage, scene.road)
        self.add_sky_and_sun()
        for _ in range(60):
            app.update()
        put_frost_on_trees(self.stage)
        base.fixed_exposure()
        set_renderer({f"{name}/enabled": True for name in ("reflections", "indirectDiffuse", "ambientOcclusion")})
        self.daylight = Daylight(self.stage)

    def add_roadside(self):
        """Add what stands along the road."""
        raise NotImplementedError

    def add_sky_and_sun(self):
        """Add the sky image, and the sun if it shines."""
        surface = self.scene.surface
        sky = UsdLux.DomeLight.Define(self.stage, "/World/Sky")
        sky.CreateIntensityAttr(SKY_BRIGHTNESS * surface.sky_light)
        sky.CreateTextureFileAttr(str(assets() / "snow" / f"sky_{surface.sky}.png"))
        sky.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
        sun = UsdLux.DistantLight.Define(self.stage, "/World/Sun")
        sun.CreateIntensityAttr(SUN_BRIGHTNESS if surface.low_sun else 0.0)
        sun.CreateAngleAttr(0.53)
        sun.CreateColorAttr(Gf.Vec3f(1.0))
        if surface.low_sun:
            sun.CreateEnableColorTemperatureAttr(True)
            sun.CreateColorTemperatureAttr(SUN_TEMPERATURE)
        height, to_the_left = self.low_sun if surface.low_sun else USUAL_SUN
        ahead = float(self.scene.road.centre_line(self.scene.scene_start + 60.0)[3])
        turned = math.degrees(ahead) + to_the_left + 90.0
        UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(90.0 - height, 0.0, turned))

    def finish(self, road_users: RoadUsers):
        """Cover the licence plates with snow."""
        cover_licence_plates(self.stage, self.materials["far_snow"])

    def adjust_exposure(self, look: Callable[[int], np.ndarray]):
        """Choose the film sensitivity at which the bright snow is just not white, and keep it for the whole run."""
        sensitivity, tried = 100.0, []
        image = look(6)
        for _ in range(8):
            brightness = float(np.percentile(image.max(2)[::4, ::4] / np.float32(255.0), 100 * (1 - BRIGHTEST)))
            tried.append({"film_iso": sensitivity, "brightness": brightness})
            if abs(brightness - WANTED) < CLOSE_ENOUGH:
                break
            change = (WANTED**2.2 / max(brightness, 0.02) ** 2.2) ** 0.85
            sensitivity = float(np.clip(sensitivity * change, 2.0, 50000.0))
            set_renderer({"post/tonemap/filmIso": sensitivity})
            image = look(2)
        self.exposure_file.write_text(json.dumps({"film_iso": sensitivity, "tried": tried}, indent=1) + "\n")


def put_frost_on_trees(stage: Usd.Stage):
    """Make needles and branches lighter and greyer, as if there was snow on them."""
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Trees")):
        if not prim.IsA(UsdShade.Shader):
            continue
        shader = UsdShade.Shader(prim)
        if any(word in shader_name(shader) for word in ("needle", "leaf", "branch")):
            tone(shader, 1.7, 0.8, (0.90, 0.95, 1.0))


def cover_licence_plates(stage: Usd.Stage, snow: UsdShade.Material):
    """Cover all licence plates with snow, because the vehicle models show a made-up number."""
    actors = stage.GetPrimAtPath("/World/Actors")
    for prim in Usd.PrimRange(actors) if actors else []:
        if not any(word in prim.GetName().lower() for word in LICENCE_PLATE):
            continue
        if prim.GetTypeName() in ("Mesh", "GeomSubset"):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(snow, UsdShade.Tokens.strongerThanDescendants)
        elif prim.IsA(UsdShade.Material):
            for output in ("surface", "displacement", "volume"):
                attribute = prim.GetAttribute(f"outputs:mdl:{output}")
                if attribute:
                    attribute.SetConnections([])
            shader = UsdShade.Shader(stage.GetPrimAtPath(f"{snow.GetPath()}/Shader"))
            UsdShade.Material(prim).CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
