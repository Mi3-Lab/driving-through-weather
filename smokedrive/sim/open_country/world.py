"""What the stages of the desert interstate and the farm road share: light, exposure, lamps and reflectors."""

import math

import numpy as np
from isaacsim import SimulationApp
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt

from smokedrive.config import RunConfig
from smokedrive.scenes.open_country import OpenScene
from smokedrive.sim import night
from smokedrive.sim.open_country.daylight import OpenDaylight
from smokedrive.sim.open_country.materials import Materials
from smokedrive.sim.open_country.signs import LOW_BEAM, Reflectors, add_signs
from smokedrive.sim.render_settings import set_renderer
from smokedrive.sim.road_users import RoadUsers
from smokedrive.sim.usd import create_mesh, grid_faces, to_gf, tone_library_plants
from smokedrive.sim.vehicle import Car
from smokedrive.sim.worlds import base

SKY_BRIGHTNESS, NIGHT_SKY_BRIGHTNESS = 420.0, 6.0
FOG_LOW_BEAM = 0.02  # by day in fog or dust, as a share of that
# lamps of the others by day in fog or dust, when everybody drives with lights on
BAD_WEATHER_LAMPS = {"head": 1.2e6, "tail": 6.0e4, "brake": 3.0e5, "hazard": 3.0e5, "red": 4.0e5}
# lamps of the others at night, as brightness times area. For the headlights it is the brightness itself: that of ours,
# times 1.4 squared because their lamps have a radius of 0.05 m and ours of 0.07 m, and 0.8 of that.
NIGHT_LAMPS = {"tail": 100.0, "brake": 900.0, "hazard": 900.0, "red": 3200.0, "head": LOW_BEAM * 1.4**2 * 0.8}
LAMP_RADIUS = 0.06


class OpenWorld(base.World):
    """A road in open country, ready to render. Each of the two roads has its own subclass."""

    def __init__(self, app: SimulationApp, scene: OpenScene, config: RunConfig):
        """Build the stage of a scene."""
        self.stage = base.new_stage(app, updates=20)
        self.scene, self.road, self.air = scene, scene.road, scene.air
        self.beam_file = config.path("low_beam.ies")
        self.materials = Materials(self.stage, scene.family)
        self.reflectors = Reflectors(self.stage, self.road, self.materials)
        self.yard_lamp, self.road_users = None, None
        # dressed with plants and props from a little behind our start to where a car can get in 24 s
        self.first, self.last = scene.ego_start - 40.0, scene.ego_start + scene.start_speed * 24.0 + 120.0
        self.add_road()
        self.add_ground()
        self.add_surroundings()
        signs = self.road.signs(scene.scene_start)
        add_signs(self.stage, self.road, signs, self.materials, self.reflectors, self.air.night)
        for _ in range(60):
            app.update()
        tone_library_plants(self.stage, "/World/Roadside")
        self.tone_plants()
        self._add_sky_and_sun()
        base.fixed_exposure(self.air.film_iso)
        set_renderer({"directLighting/sampledLighting/enabled": True})
        if self.air.night:
            night.linear_images(self.air.film_iso)
        self.daylight = OpenDaylight(self.stage, self.air.medium, self.air.night)

    def add_road(self):
        """Add pavement, paint and what belongs to the road itself."""
        raise NotImplementedError

    def add_ground(self):
        """Add the terrain beside the road and out to the horizon."""
        raise NotImplementedError

    def add_surroundings(self):
        """Add plants and everything else that stands beside the road."""
        raise NotImplementedError

    def tone_plants(self):
        """Give the plants the colours of this country."""
        raise NotImplementedError

    def add_asphalt_material(self, image: str):
        """Make the pavement, which is darker and glossier when fog has made it damp."""
        material, _ = self.materials.make("asphalt", f"{image}_albedo", f"{image}_rough", normal="asphalt_normal")
        path = material.GetPath()
        if self.air.night:  # our headlights graze the road and would exaggerate its bumps
            normal = self.stage.GetPrimAtPath(f"{path}/Normal")
            normal.GetAttribute("inputs:scale").Set(Gf.Vec4f(0.5, 0.5, 2.0, 1.0))
            normal.GetAttribute("inputs:bias").Set(Gf.Vec4f(-0.25, -0.25, -1.0, 0.0))
        if self.air.medium == "fog":
            for name, share in (("Rough", 0.68), ("Albedo", 0.80)):
                texture = UsdShade.Shader(self.stage.GetPrimAtPath(f"{path}/{name}"))
                scale = texture.CreateInput("scale", Sdf.ValueTypeNames.Float4)
                scale.Set(Gf.Vec4f(share, share, share, 1.0))
        return material

    def add_far_ground(self, half: float, cell: float):
        """Add the terrain out to the horizon in coarse squares, sunk a little under the fine ground near the road."""
        centre = self.road.xy[len(self.road.xy) // 2]
        gx = np.arange(centre[0] - half, centre[0] + half + 1, cell)
        gy = np.arange(centre[1] - half, centre[1] + half + 1, cell)
        X, Y = np.meshgrid(gx, gy)
        _, _, away = self.road.project_many(X, Y)
        sunk = 1.6 * (1 - np.clip((away.reshape(X.shape) - 120.0) / 60.0, 0, 1))
        points = np.stack([X, Y, self.road.ground_z(X, Y) - sunk], -1).reshape(-1, 3)
        width = len(gx)
        faces = grid_faces(len(gy), width)[:, [0, 3, 2, 1]]  # the corners in the other order
        normals = np.tile(np.float32([0, 0, 1]), (len(points), 1))
        far = create_mesh(
            self.stage, "/World/Terrain", points, faces, self.materials["ground"], points[:, :2] / 40.0, normals
        )
        second = UsdGeom.PrimvarsAPI(far).CreatePrimvar(
            "st1", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
        )
        second.Set(Vt.Vec2fArray.FromNumpy((points[:, :2] / 7.0).astype(np.float32)))

    def _add_sky_and_sun(self):
        """Add an even sky light and the sun. The sky that is seen is drawn by the weather."""
        air = self.air
        sky = UsdLux.DomeLight.Define(self.stage, "/World/Sky")
        if air.night:
            sky.CreateIntensityAttr(NIGHT_SKY_BRIGHTNESS)
            sky.CreateColorAttr(Gf.Vec3f(0.55, 0.65, 1.0))
        else:
            sky.CreateIntensityAttr(SKY_BRIGHTNESS * air.sky_brightness)
            sky.CreateColorAttr(Gf.Vec3f(0.62, 0.78, 1.0) if air.sun_height >= 10 else Gf.Vec3f(0.80, 0.80, 0.95))
        sun = UsdLux.DistantLight.Define(self.stage, "/World/Sun")
        sun.CreateIntensityAttr(0.0 if air.night else air.sun_brightness)
        sun.CreateColorAttr(Gf.Vec3f(*air.sun_colour))
        sun.CreateAngleAttr(0.53 if air.sun_height > 10 else 1.2)
        ahead = float(self.road.centre_line(self.scene.scene_start + 150.0)[3])
        height, turned = math.radians(air.sun_height), ahead + math.radians(air.sun_direction)
        flat = math.cos(height)
        to_sun = np.array([flat * math.cos(turned), flat * math.sin(turned), math.sin(height)])
        matrix = np.eye(4)  # lights shine along their -z axis
        matrix[:3, 0] = np.cross((0.0, 0.0, 1.0), to_sun) / np.linalg.norm(np.cross((0.0, 0.0, 1.0), to_sun))
        matrix[:3, 1] = np.cross(to_sun, matrix[:3, 0])
        matrix[:3, 2] = to_sun
        UsdGeom.Xformable(sun).MakeMatrixXform().Set(to_gf(matrix))

    def finish(self, road_users: RoadUsers):
        """Make the lamps fit the condition and switch on our headlights when it is needed."""
        self.road_users = road_users
        dim = self.air.medium is not None and not self.air.night
        if self.air.night or dim:
            night.write_beam_file(self.beam_file)
        if self.air.night:
            night.add_our_low_beams(self.stage, LOW_BEAM, self.beam_file)
            self.lamps = night.reshape_lamps(self.stage, road_users, NIGHT_LAMPS, self.beam_file)
            if self.yard_lamp:
                self._add_yard_lamp()
            return
        if dim:
            night.add_our_low_beams(self.stage, LOW_BEAM * FOG_LOW_BEAM, self.beam_file)
            road_users.lamp_brightness.update(BAD_WEATHER_LAMPS)
        for lamps in road_users.lamps.values():
            for name, lamp in lamps:
                night.show(lamp.GetPrim())
                if name != "head":
                    lamp.GetRadiusAttr().Set(LAMP_RADIUS)

    def _add_yard_lamp(self):
        """Light the sodium lamp of the farm."""
        lamp = UsdLux.SphereLight.Define(self.stage, "/World/Farm/yard_light")
        lamp.CreateRadiusAttr(0.15)
        lamp.CreateColorAttr(Gf.Vec3f(1.0, 0.62, 0.28))
        lamp.CreateIntensityAttr(LOW_BEAM * 0.35)
        night.show(lamp.GetPrim())
        UsdGeom.Xformable(lamp).AddTranslateOp().Set(Gf.Vec3d(*self.yard_lamp))
        street = {"role": None, "name": "street", "position": list(self.yard_lamp), "radius": 0.22}
        self.lamps = [*self.lamps, street]

    def animate(self, t: float, car: Car):
        """Show brake lamps only while somebody brakes, and at night let the reflectors answer our headlights."""
        self._show_braking(t)
        if self.air.night:
            # 3.912 = ln(50): at the visibility, 2 % of the contrast is left
            extinction = 3.912 / self.air.visibility if self.air.medium == "fog" else 0.0
            self.reflectors.update(car, extinction)

    def _show_braking(self, t: float):
        """Keep only one of the tail and brake lamps of each car in the stage, because both sit in the same place."""
        if not self.road_users:
            return
        braking = {actor.role: actor.lights.get("brake", False) for actor in self.scene.actors(t)}
        for role, lamps in self.road_users.lamps.items():
            names = [name for name, _ in lamps]
            if "brake" not in names or "tail" not in names:
                continue
            for name, lamp in lamps:
                if name in ("tail", "brake"):
                    shown = UsdGeom.Imageable(lamp.GetPrim())
                    if (name == "brake") == bool(braking[role]):
                        shown.MakeVisible()
                    else:
                        shown.MakeInvisible()
