"""Fences, power line, farms and signs along the snowy highway."""

import numpy as np
from pxr import Gf, Usd, UsdGeom

from smokedrive.scenes.snow_road import PrairieRoad
from smokedrive.sim.snow.materials import Materials
from smokedrive.sim.snow.roadside import add_band, add_rods, add_signs, beside, every, on_snow
from smokedrive.sim.usd import add_box, add_boxes, add_cylinder, bind

FENCE = 24.0  # offset from the centre line
WIRES = (0.45, 0.75, 1.05)  # heights
POWER_LINE, POLE_SPACING, SAG = -18.0, 55.0, 0.95
SNOW_FENCES = ((220.0, 560.0), (1020.0, 1420.0), (1900.0, 2240.0), (2560.0, 2900.0))  # from and to along the road
MAILBOXES = (690.0, 1265.0, 2340.0, 2905.0)
HOUSES = ((1265.0, -85.0), (2905.0, -70.0))  # distance along the road, offset
FARMS = ((700.0, 260.0), (2350.0, -310.0))
GRAIN_BINS = ((0.0, 4.6, 7.5), (11.5, 4.0, 6.2), (22.0, 5.4, 8.6))  # metres along the road, radius, height


def add_roadside(stage: Usd.Stage, road: PrairieRoad, materials: Materials):
    """Add everything along the road."""
    add_fences(stage, road, materials)
    add_power_line(stage, road, materials)
    signs = -(road.paved + 2.0)
    limits, warning = np.array([330.0, 1180.0, 2050.0, 2900.0]), np.array([1400.0])
    add_signs(stage, "Speed", road, limits, signs, materials, (0.6, 0.75), 1.6, "sign_speed")
    add_signs(stage, "CurveWarn", road, warning, signs, materials, (0.9, 0.9), 1.6, "sign_curve", diamond=True)
    add_mailboxes(stage, road, materials)
    add_snow_fences(stage, road, materials)
    for k, (s, lateral) in enumerate(HOUSES):
        add_house(stage, road, materials, k, s, lateral)
    for k, (s, lateral) in enumerate(FARMS):
        add_farm(stage, road, materials, k, s, lateral)


def add_fences(stage: Usd.Stage, road: PrairieRoad, materials: Materials):
    """Add white posts at the edge of the road and wire fences along the fields."""
    for name, side in (("L", 1), ("R", -1)):
        s = every(road, 80.0, start=20.0)
        edge = beside(road, s, side * (road.paved + 0.45), 0.55)
        heading = road.centre_line(s)[3]
        add_boxes(stage, f"/World/Props/Delin{name}", materials["white"], edge, (0.03, 0.10, 1.15), heading)
        posts = on_snow(road, every(road, 4.0, start=2.0, jitter=0.15, seed=11 + side), side * FENCE, 0.55)
        add_rods(stage, f"/World/Props/FencePosts{name}", materials["wood"], posts, (0.11, 0.11, 1.35))
        ground = on_snow(road, road.s[::4], side * FENCE, 0.0)
        for k, height in enumerate(WIRES):
            low, high = ground + [0, 0, height - 0.008], ground + [0, 0, height + 0.008]
            add_band(stage, f"/World/Props/FenceWire{name}{k}", materials["steel"], low, high)


def add_power_line(stage: Usd.Stage, road: PrairieRoad, materials: Materials):
    """Add wooden poles with three wires that sag between them."""
    s = every(road, POLE_SPACING, start=12.0)
    ground = on_snow(road, s, POWER_LINE, 0.0)
    heading = road.centre_line(s)[3]
    add_rods(stage, "/World/Props/UtilPoles", materials["wood"], ground + [0, 0, 4.6], (0.27, 0.27, 9.6))
    add_boxes(stage, "/World/Props/UtilArms", materials["wood"], ground + [0, 0, 8.7], (0.12, 2.4, 0.14), heading)
    along = np.arange(s[0], s[-1] + 0.01, POLE_SPACING / 10.0)
    between = ((along - s[0]) / POLE_SPACING) % 1.0
    height = np.interp(along, s, ground[:, 2]) + 8.82 - SAG * 4 * between * (1 - between)
    for k, offset in enumerate((-1.05, 0.0, 1.05)):
        wire = beside(road, along, POWER_LINE + offset, 0.0)
        wire[:, 2] = height
        add_band(stage, f"/World/Props/UtilWire{k}", materials["black"], wire - [0, 0, 0.012], wire + [0, 0, 0.012])


def add_mailboxes(stage: Usd.Stage, road: PrairieRoad, materials: Materials):
    """Add a few mailboxes with snow on top."""
    s = np.array(MAILBOXES)
    heading = road.centre_line(s)[3]
    for name, height, size, material in (
        ("MailPost", 0.5, (0.09, 0.09, 1.1), "wood"),
        ("MailBox", 1.15, (0.48, 0.17, 0.21), "black"),
        ("MailSnow", 1.29, (0.50, 0.19, 0.07), "far_snow"),
    ):
        middle = beside(road, s, -(road.paved + 2.3), height)
        add_boxes(stage, f"/World/Props/{name}", materials[material], middle, size, heading)


def add_snow_fences(stage: Usd.Stage, road: PrairieRoad, materials: Materials):
    """Add board fences that catch the blowing snow, on the side where the wind comes from."""
    for j, (first, last) in enumerate(SNOW_FENCES):
        s = road.s[(road.s >= first) & (road.s <= last)][::3]
        ground = on_snow(road, s, FENCE + 12.0 + 4.0 * (j % 2), 0.0)
        for k in range(5):
            low, high = ground + [0, 0, 0.22 + 0.27 * k], ground + [0, 0, 0.40 + 0.27 * k]
            add_band(stage, f"/World/Props/SnowFence{j}_{k}", materials["fence_wood"], low, high)
        middle, heading = ground + [0, 0, 0.85], road.centre_line(s)[3]
        path = f"/World/Props/SnowFencePosts{j}"
        add_boxes(stage, path, materials["wood"], middle, (0.10, 0.10, 1.8), heading)


def add_house(stage: Usd.Stage, road: PrairieRoad, materials: Materials, k: int, s: float, lateral: float):
    """Add a farmhouse and a garage with snow on their roofs."""
    x, y, z, heading = _place(road, s, lateral)
    for name, size, height, material, along in (
        ("House", (11.0, 8.0, 5.2), 2.6, "house", 0.0),
        ("HouseRoof", (11.8, 8.8, 0.5), 5.4, "far_snow", 0.0),
        ("Garage", (6.5, 6.5, 3.2), 1.6, "barn_red", 14.0),
        ("GarageRoof", (7.0, 7.0, 0.4), 3.35, "far_snow", 14.0),
    ):
        middle = x + np.cos(heading) * along, y + np.sin(heading) * along, z + height
        add_box(stage, f"/World/Props/{name}{k}", size, materials[material], middle, heading)


def add_farm(stage: Usd.Stage, road: PrairieRoad, materials: Materials, j: int, s: float, lateral: float):
    """Add three grain bins and a shed, some hundred metres away."""
    heading = float(road.centre_line(s)[3])
    x0, y0, _, _ = (float(v) for v in road.pose(s, lateral))
    for k, (along, radius, height) in enumerate(GRAIN_BINS):
        x, y = x0 + np.cos(heading) * along, y0 + np.sin(heading) * along
        z = float(road.ground_z(np.array([x]), np.array([y]))[0])
        path = f"/World/Props/Bin{j}_{k}"
        add_cylinder(stage, path, radius, height, materials["zinc"], (x, y, z + height / 2))
        roof = UsdGeom.Cone.Define(stage, f"/World/Props/BinRoof{j}_{k}")
        roof.CreateAxisAttr("Z")
        roof.CreateHeightAttr(radius * 0.55)
        roof.CreateRadiusAttr(radius + 0.15)
        UsdGeom.Xformable(roof).AddTranslateOp().Set(Gf.Vec3d(x, y, z + height + radius * 0.275))
        bind(stage, f"/World/Props/BinRoof{j}_{k}", materials["zinc" if k == 1 else "snow"])
    x, y, z, heading = _place(road, s, lateral + 22.0 * np.sign(lateral))
    add_box(stage, f"/World/Props/Shed{j}", (20.0, 10.0, 4.6), materials["barn_red"], (x, y, z + 2.3), heading)
    add_box(stage, f"/World/Props/ShedRoof{j}", (20.6, 10.6, 0.35), materials["snow"], (x, y, z + 4.78), heading)


def _place(road: PrairieRoad, s: float, lateral: float) -> tuple[float, float, float, float]:
    """Get position and heading of a building that stands on the snow."""
    x, y, _, heading = (float(v) for v in road.pose(s, lateral))
    return x, y, float(road.ground_z(np.array([x]), np.array([y]))[0]), heading
