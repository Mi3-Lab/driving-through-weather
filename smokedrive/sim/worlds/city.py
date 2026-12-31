"""The city: a few blocks of streets with apartment buildings, trees and parked cars."""

from isaacsim import SimulationApp
from pxr import Gf, UsdGeom, UsdLux

from smokedrive.config import RunConfig
from smokedrive.scenes.city import CityScene
from smokedrive.sim.city.buildings import add_buildings
from smokedrive.sim.city.ground import add_ground
from smokedrive.sim.city.materials import Materials, image
from smokedrive.sim.city.street_side import add_obstacle, add_parked_cars, add_street_side
from smokedrive.sim.daylight import Daylight
from smokedrive.sim.render_settings import set_renderer
from smokedrive.sim.road_users import RoadUsers
from smokedrive.sim.vehicle_paint import correct_vehicle_paint
from smokedrive.sim.worlds import base

SKY = "sky_kloofendal_48d_partly_cloudy_puresky.hdr"
SKY_BRIGHTNESS, SUN_BRIGHTNESS = 700.0, 5200.0
SUN_HEIGHT, SUN_DIRECTION = 48.0, -125.0  # degrees; counterclockwise from east
SUN_COLOUR = (1.0, 0.96, 0.90)

# how much each kind of smoke reddens the daylight; the others 0.8
REDDENING = {
    "smoke": 1.0,
    "600m": 0.45,
    "300m": 0.5,
    "150m": 0.6,
    "150m_ground": 0.45,
    "90m": 0.75,
    "50m_wall": 0.75,
}


class World(base.World):
    """The city, ready to render."""

    render_passes = 8
    lamp_brightness = {"hazard": 1 / 3, "head": 7 / 24, "tail": 5 / 16, "brake": 0.3}

    def __init__(self, app: SimulationApp, scene: CityScene, config: RunConfig):
        """Build the stage of a scene."""
        self.stage = base.new_stage(app)
        self.add_sky()
        materials = Materials(self.stage)
        add_ground(self.stage, scene.layout, materials)
        add_buildings(self.stage, scene.layout, materials)
        add_street_side(self.stage, scene.layout, materials)
        for obstacle in scene.obstacles:
            add_obstacle(self.stage, obstacle, materials)
        add_parked_cars(self.stage, scene.layout, app.update)
        for _ in range(40):
            app.update()
        self.set_up_renderer()
        self.daylight = Daylight(
            self.stage,
            reddening=REDDENING.get(config.condition, 0.8),
            sun_colour=SUN_COLOUR if config.condition == "clear" else (1.0, 1.0, 1.0),
            sun_dimming=0.92,
        )

    def add_sky(self):
        """Add the sky image and the sun."""
        sky = UsdLux.DomeLight.Define(self.stage, "/World/Sky")
        sky.CreateIntensityAttr(SKY_BRIGHTNESS)
        sky.CreateTextureFileAttr(str(image(SKY)))
        sky.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
        sky.CreateColorAttr(Gf.Vec3f(1.0))

        sun = UsdLux.DistantLight.Define(self.stage, "/World/Sun")
        sun.CreateIntensityAttr(SUN_BRIGHTNESS)
        sun.CreateAngleAttr(0.9)  # a little wider than the real sun, as in thin haze
        sun.CreateColorAttr(Gf.Vec3f(*SUN_COLOUR))
        base.aim_sun(sun, SUN_DIRECTION, SUN_HEIGHT)

    def set_up_renderer(self):
        """Set the exposure and turn on reflections, indirect light and leaves with sharp edges."""
        base.fixed_exposure()
        set_renderer(
            {
                "reflections/enabled": True,
                "reflections/maxRoughness": 0.6,
                "indirectDiffuse/enabled": True,
                "ambientOcclusion/enabled": True,
                "directLighting/sampledLighting/enabled": True,
                "shadows/enabled": True,
                "post/lensFlares/enabled": False,
                "raytracing/fractionalCutoutOpacity": False,  # half-transparent leaves would have no distance
            }
        )

    def finish(self, road_users: RoadUsers):
        """Move the lamps of the vehicles outwards and turn them away, or they would light the whole car in smoke."""
        actors = self.stage.GetPrimAtPath("/World/Actors")
        for actor in actors.GetChildren() if actors else []:
            for prim in actor.GetChildren():
                if not prim.IsA(UsdLux.SphereLight):
                    continue
                lamp = UsdLux.SphereLight(prim)
                lamp.GetRadiusAttr().Set(0.05)
                xform = UsdGeom.Xformable(prim)
                place = xform.GetOrderedXformOps()[0]
                x, y, z = place.Get()
                outwards = 1.0 if x > 0 else -1.0
                place.Set(Gf.Vec3d(x + 0.15 * outwards, y, z))
                if not prim.GetName().startswith("head"):  # those already are beams
                    xform.AddRotateYOp().Set(-90.0 * outwards)
                    beam = UsdLux.ShapingAPI.Apply(prim)
                    beam.CreateShapingConeAngleAttr(62.0)
                    beam.CreateShapingConeSoftnessAttr(0.5)
        for path in ("/World/Actors", "/World/Street/Parked"):  # their pink rear lamps have to be red
            correct_vehicle_paint(self.stage, path, paint=False)
