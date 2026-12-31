"""Ribbons along the road, lamps and road signs."""

import math
from collections.abc import Callable

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdLux

from smokedrive.scenes.rain_road import RainRoad
from smokedrive.sim.rain.materials import Materials, material, texture
from smokedrive.sim.usd import add_cylinder, create_mesh, grid_faces, grid_normals
from smokedrive.weather.rain_conditions import RainCondition


def strip(
    stage: Usd.Stage,
    path: str,
    road: RainRoad,
    s: np.ndarray,
    lateral: np.ndarray,
    look,
    height: Callable | None = None,
    raise_by: float = 0.0,
    tile: float = 4.0,
    road_image: tuple[float, float] | None = None,
):
    """Make a ribbon along the road with vertices at distances `s` and offsets `lateral`.

    Its height follows the road, `raise_by` above it, unless `height(s, lateral)` is given. Images repeat every `tile`
    metres, or, if `road_image` gives width and length of the road's image, once across the road and along it.
    """
    s, lateral = np.meshgrid(s, lateral, indexing="ij")
    x, y, _, _ = road.pose(s, lateral)
    z = height(s, lateral) if height else np.interp(s, road.s, road.z) + raise_by
    points = np.stack([x, y, z], -1)
    normals, faces = grid_normals(points), grid_faces(*s.shape)
    if road_image:
        width, length = road_image
        st = np.stack([(lateral + width / 2) / width, s / length], -1)
    else:
        st = np.stack([x / tile, y / tile], -1)
    create_mesh(stage, path, points.reshape(-1, 3), faces, look, st.reshape(-1, 2), normals.reshape(-1, 3))


def add_lamp(
    stage: Usd.Stage,
    path: str,
    position: tuple,
    brightness: float,
    colour: tuple,
    radius: float = 0.12,
    cone: float | None = None,
):
    """Add a round lamp; with a cone it shines down only."""
    lamp = UsdLux.SphereLight.Define(stage, path)
    lamp.CreateRadiusAttr(radius)
    lamp.CreateColorAttr(Gf.Vec3f(*colour))
    lamp.CreateIntensityAttr(float(brightness))
    UsdGeom.Xformable(lamp).AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    if cone is not None:
        shaping = UsdLux.ShapingAPI.Apply(lamp.GetPrim())
        shaping.CreateShapingConeAngleAttr(float(cone))
        shaping.CreateShapingConeSoftnessAttr(0.35)


def add_sign(
    stage: Usd.Stage,
    path: str,
    road: RainRoad,
    s: float,
    lateral: float,
    image: str,
    diamond: bool,
    materials: Materials,
    condition: RainCondition,
):
    """Put up a road sign that faces the traffic in the direction of increasing s."""
    x, y, _, heading = (float(v) for v in road.pose(s, lateral))
    z = float(road.ground_height(s, lateral))
    UsdGeom.Xform.Define(stage, path)
    add_cylinder(stage, f"{path}/Post", 0.03, 3.0, materials["steel"], (x, y, z + 1.5))
    right = np.array([-math.sin(heading), math.cos(heading), 0.0]) * -1  # as seen by the driver who reads it
    up = np.array([0.0, 0.0, 1.0])
    middle = np.array([x, y, z + 2.55]) - 0.04 * np.array([math.cos(heading), math.sin(heading), 0.0])
    if diamond:
        r = 0.54
        points = [middle - up * r, middle + right * r, middle + up * r, middle - right * r]
        st = [(0.5, 0.0), (1.0, 0.5), (0.5, 1.0), (0.0, 0.5)]
    else:
        half_width, half_height = 0.305, 0.38
        points = [
            middle - right * half_width - up * half_height,
            middle + right * half_width - up * half_height,
            middle + right * half_width + up * half_height,
            middle - right * half_width + up * half_height,
        ]
        st = [(0, 0), (1, 0), (1, 1), (0, 1)]
    reflecting = {}
    if condition.dim:  # signs throw light back, which shows when it is dark
        reflecting = {
            "enable_emission": True,
            "emissive_color_texture": texture(image),
            "emissive_color": (1.0, 1.0, 1.0),
            "emissive_intensity": 420.0 / condition.sensitivity,
        }
    look = material(
        stage,
        f"Sign_{path.rsplit('/', 1)[-1]}",
        diffuse_texture=texture(image),
        reflection_roughness_constant=0.25 if condition.wet else 0.5,
        specular_level=0.5,
        **reflecting,
    )
    create_mesh(stage, f"{path}/Panel", np.array(points), np.array([[0, 1, 2, 3]]), look, st)
