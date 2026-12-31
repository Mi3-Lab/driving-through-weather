"""The city street: its surfaces, cross streets, lamps, traffic lights, poles, wires and street furniture."""

import math

import numpy as np
from pxr import Gf, Usd, UsdGeom

from smokedrive.scenes.rain_road import CityRoad
from smokedrive.sim.rain.materials import Materials, glowing, material
from smokedrive.sim.rain.shapes import add_lamp, add_sign, strip
from smokedrive.sim.usd import add_box, add_cylinder, bind, create_mesh
from smokedrive.weather.rain_conditions import RainCondition

ROAD_IMAGE = (19.2, 120.0)  # width and length that the image of the road covers, in metres
LAMP_COLOUR = (1.0, 0.86, 0.66)
GREEN = (0.05, 1.0, 0.45)


def mid_block_runs(road: CityRoad, s: np.ndarray, streets: list[float]) -> list[np.ndarray]:
    """Split the distances of a stretch into the pieces between cross streets."""
    crossing = np.zeros(len(s), bool)
    for street in streets:
        crossing |= np.abs(s - street) < road.cross_half_width + 5.0
    k = np.flatnonzero(~crossing)
    if not len(k):
        return []
    breaks = np.flatnonzero(np.diff(k) > 1)
    runs = [s[k[i] : k[j] + 1] for i, j in zip(np.r_[0, breaks + 1], np.r_[breaks, len(k) - 1])]
    return [run for run in runs if len(run) >= 3]


def add_surfaces(stage: Usd.Stage, road: CityRoad, s: np.ndarray, streets: list[float], materials: Materials):
    """Add the road, gutters, kerbs, planting strips, sidewalks and the ground behind them."""
    across = [-8.55, -5.4, -1.8, 1.8, 5.4, 8.55]
    strip(stage, "/World/Road/Asphalt", road, s, across, materials["road"], road_image=ROAD_IMAGE)
    kerb = road.kerb_height

    def level(s: np.ndarray) -> np.ndarray:
        """Get the height of the road."""
        return np.interp(s, road.s, road.z)

    def gutter_height(s: np.ndarray, lateral: np.ndarray) -> np.ndarray:
        """The gutter drains towards the kerb."""
        return level(s) - 0.035 * (np.abs(lateral) - 8.55) / 0.45

    def kerb_height(s: np.ndarray, lateral: np.ndarray) -> np.ndarray:
        """The face and the top of the kerb."""
        return level(s) + np.where(np.abs(lateral) > 9.0005, kerb, -0.035)

    runs = list(enumerate(mid_block_runs(road, s, streets)))
    concrete = materials["concrete"]
    for n, run in runs:
        for name, side in (("L", 1), ("R", -1)):
            tag = f"{name}{n}"
            gutter, edge = side * np.array([8.55, 9.0]), side * np.array([9.0, 9.001, 9.15])
            strip(stage, f"/World/Road/Gutter{tag}", road, run, gutter, concrete, height=gutter_height, tile=2.0)
            strip(stage, f"/World/Road/Curb{tag}", road, run, edge, concrete, height=kerb_height, tile=2.0)
            planting, walk = side * np.array([9.15, 10.8]), side * np.array([10.8, 12.8])
            path = f"/World/Terrain/Strip{tag}"
            strip(stage, path, road, run, planting, materials["grass"], raise_by=kerb - 0.02, tile=3.0)
            path = f"/World/Terrain/Walk{tag}"
            strip(stage, path, road, run, walk, materials["walk"], raise_by=kerb, tile=1.5)
    for n, run in runs:
        coarse = np.unique(np.r_[run[::4], run[-1]])
        for name, side in (("L", 1), ("R", -1)):
            behind = side * np.array([12.8, 20.0, 35.0, 60.0, 110.0, 200.0])
            path = f"/World/Terrain/Lot{name}{n}"
            strip(stage, path, road, coarse, behind, materials["lot"], raise_by=kerb - 0.03, tile=8.0)


def add_cross_streets(
    stage: Usd.Stage,
    road: CityRoad,
    streets: list[float],
    materials: Materials,
    condition: RainCondition,
):
    """Add the cross streets with their crosswalks and stop lines."""
    paint = material(
        stage,
        "PaintDecal",
        diffuse_color_constant=(0.50, 0.50, 0.48) if condition.wet else (0.62, 0.62, 0.59),
        reflection_roughness_constant=0.16 if condition.wet else 0.6,
    )
    half = road.cross_half_width
    asphalt = materials["cross_street"]
    for n, street in enumerate(streets):
        s = np.arange(street - half - 5.0, street + half + 5.01, 2.5)
        for name, side in (("L", 1), ("R", -1)):
            beside = side * np.array([8.55, 12.8, 30.0, 80.0, 160.0])
            strip(stage, f"/World/Road/Cross{n}{name}", road, s, beside, asphalt, tile=8.0)
        middle = np.arange(street - half, street + half + 0.01, 2.5)
        path = f"/World/Road/CrossBox{n}"
        strip(stage, path, road, middle, [-8.55, 0.0, 8.55], asphalt, raise_by=0.008, tile=8.0)
        lines = ((-half - 4.2, -half - 3.9), (-half - 1.3, -half - 1.0), (half + 1.0, half + 1.3))
        for j, (a, b) in enumerate((*lines, (half + 3.9, half + 4.2))):
            path = f"/World/Road/Xwalk{n}_{j}"
            strip(stage, path, road, [street + a, street + b], [-8.55, 8.55], paint, raise_by=0.012)
        before, after = [street - half - 6.0, street - half - 5.4], [street + half + 5.4, street + half + 6.0]
        strip(stage, f"/World/Road/StopR{n}", road, before, [-8.55, -1.8], paint, raise_by=0.012)
        strip(stage, f"/World/Road/StopL{n}", road, after, [1.8, 8.55], paint, raise_by=0.012)


def add_street_lamps(
    stage: Usd.Stage,
    road: CityRoad,
    first: float,
    last: float,
    materials: Materials,
    condition: RainCondition,
) -> list[tuple]:
    """Add the street lamps and get x, y, z and radius of their lenses."""
    brightness = (5000.0 if condition.night else 25000.0) * condition.street_lamps
    luminaire = glowing(stage, "Luminaire", (1.0, 0.88, 0.70), brightness)
    steel, dark = materials["steel"], materials["dark"]
    lenses = []
    for name, s, side in road.street_lamps(first, last):
        # the pole stands behind the sidewalk, so that its mast does not cross the wide front camera
        reach = road.LAMP_POLE - 9.45
        x, y, z, heading = (float(v) for v in road.pose(s, side * road.LAMP_POLE))
        z += road.kerb_height
        left = np.array([-math.sin(heading), math.cos(heading)])
        path = f"/World/Furniture/{name}"
        UsdGeom.Xform.Define(stage, path)
        add_cylinder(stage, f"{path}/Pole", 0.085, 9.0, steel, (x, y, z + 4.5))
        arm = np.array([x, y]) - side * left * reach / 2
        add_box(stage, f"{path}/Arm", (0.07, reach + 0.1, 0.07), steel, (*arm, z + 9.0), heading)
        head = np.array([x, y]) - side * left * reach
        lenses.append((float(head[0]), float(head[1]), z + 8.9, 0.36))
        add_box(stage, f"{path}/Head", (0.28, 0.65, 0.10), dark, (*head, z + 8.97), heading)
        add_box(stage, f"{path}/Lens", (0.22, 0.50, 0.03), luminaire, (*head, z + 8.905), heading)
        if condition.street_lamps > 0:
            light = (*head, z + 8.80)
            add_lamp(stage, f"{path}/Light", light, 2600.0 * condition.street_lamps, LAMP_COLOUR, 0.26, cone=72.0)
    return lenses


def add_signals(stage: Usd.Stage, road: CityRoad, first: float, last: float, materials: Materials) -> list[tuple]:
    """Add the traffic lights, which show green, and get x, y, z and radius of their green lenses."""
    green = glowing(stage, "SignalGreen", GREEN, 9000.0)
    steel, dark = materials["steel"], materials["dark"]
    lenses = []
    for name, s, side in road.signals(first, last):
        x, y, z, heading = (float(v) for v in road.pose(s, side * road.SIGNAL_POLE))
        z += road.kerb_height
        left = np.array([-math.sin(heading), math.cos(heading)])
        forward = np.array([math.cos(heading), math.sin(heading)]) * (-side)  # direction of the traffic it serves
        path = f"/World/Furniture/{name}"
        UsdGeom.Xform.Define(stage, path)
        add_cylinder(stage, f"{path}/Pole", 0.13, 6.4, steel, (x, y, z + 3.2))
        arm = np.array([x, y]) - side * left * 8.0 / 2
        add_box(stage, f"{path}/Arm", (0.12, 8.0, 0.12), steel, (*arm, z + 6.2), heading)
        for k, offset in enumerate((3.1, 6.7)):
            head = np.array([x, y]) - side * left * offset
            add_box(stage, f"{path}/Head{k}", (0.30, 0.36, 1.08), dark, (*head, z + 5.45), heading)
            face = head - forward * 0.16
            for j in range(3):
                lens = UsdGeom.Sphere.Define(stage, f"{path}/Lens{k}_{j}")
                lens.CreateRadiusAttr(0.105)
                xform = UsdGeom.Xformable(lens)
                xform.AddTranslateOp().Set(Gf.Vec3d(float(face[0]), float(face[1]), z + 5.80 - 0.35 * j))
                xform.AddRotateZOp().Set(math.degrees(heading))
                xform.AddScaleOp().Set(Gf.Vec3f(0.3, 1.0, 1.0))
                bind(stage, f"{path}/Lens{k}_{j}", green if j == 2 else dark)
            lenses.append((float(face[0]), float(face[1]), z + 5.10, 0.15))
            glow = head - forward * 0.45
            add_lamp(stage, f"{path}/Glow{k}", (*glow, z + 5.10), 2500.0, GREEN, 0.10)
    return lenses


def add_wires(stage: Usd.Stage, road: CityRoad, first: float, last: float, materials: Materials):
    """Add the poles with three sagging wires along the left."""
    tops = []
    for i, s in enumerate(road.utility_poles(first, last)):
        x, y, z, heading = (float(v) for v in road.pose(s, road.UTILITY_POLE))
        z += road.kerb_height
        add_cylinder(stage, f"/World/Furniture/UPole{i}", 0.14, 11.0, materials["wood"], (x, y, z + 5.5))
        path = f"/World/Furniture/UArm{i}"
        add_box(stage, path, (0.10, 2.4, 0.12), materials["wood"], (x, y, z + 10.2), heading)
        tops.append((s, z + 10.3))
    for w, offset in enumerate((-1.05, 0.0, 1.05)):
        points, faces = [], []
        for (s_a, z_a), (s_b, z_b) in zip(tops[:-1], tops[1:]):
            for q in np.linspace(0, 1, 9):
                x, y, _, _ = (float(v) for v in road.pose(s_a + (s_b - s_a) * q, road.UTILITY_POLE + offset))
                z = z_a + (z_b - z_a) * q - 0.9 * 4 * q * (1 - q)
                k = len(points)
                points += [(x, y, z - 0.012), (x, y, z + 0.012)]
                if q > 0:
                    faces.append([k - 2, k, k + 1, k - 1])
        if faces:
            create_mesh(stage, f"/World/Furniture/Wire{w}", np.array(points), np.array(faces), materials["dark"])


def add_furniture(
    stage: Usd.Stage,
    road: CityRoad,
    first: float,
    last: float,
    streets: list[float],
    materials: Materials,
    condition: RainCondition,
    glass,
):
    """Add hydrants, bins, benches, bus shelters and speed limits."""
    red = material(
        stage,
        "HydrantRed",
        diffuse_color_constant=(0.45, 0.05, 0.04),
        reflection_roughness_constant=0.25 if condition.wet else 0.5,
    )
    wood, dark, steel = materials["wood"], materials["dark"], materials["steel"]
    n = 0
    for s in np.arange(math.ceil((first - 20) / 37.0) * 37.0 + 11.0, last + 160.0, 37.0):
        s = float(s)
        if road.near_cross_street(s, 8, streets) or not 2 < s < road.s[-1] - 2:
            continue
        side = -1 if n % 2 == 0 else 1
        kind = n % 4
        x, y, z, heading = (float(v) for v in road.pose(s, side * 10.25))
        z += road.kerb_height
        along = np.array([math.cos(heading), math.sin(heading)])
        away = np.array([-math.sin(heading), math.cos(heading)]) * side

        def place(offset: float, s: float = s, side: int = side) -> np.ndarray:
            """Get x and y at an offset from the centre line."""
            return np.array([float(v) for v in road.pose(s, side * offset)[:2]])

        path = "/World/Furniture/"
        if kind == 0:
            add_cylinder(stage, f"{path}Hyd{n}", 0.10, 0.62, red, (x, y, z + 0.31))
            add_cylinder(stage, f"{path}HydCap{n}", 0.13, 0.10, red, (x, y, z + 0.60))
        elif kind == 1:
            add_cylinder(stage, f"{path}Bin{n}", 0.27, 0.95, dark, (*place(11.1), z + 0.475))
        elif kind == 2:
            _add_bench(stage, n, place(12.45), z, heading, along, away, wood, dark)
        else:
            _add_bus_shelter(stage, n, place(12.3), z, heading, along, away, dark, steel, glass)
        n += 1
    _add_speed_limits(stage, road, first, last, streets, materials, condition)


def _add_bench(
    stage: Usd.Stage,
    n: int,
    at: np.ndarray,
    z: float,
    heading: float,
    along: np.ndarray,
    away: np.ndarray,
    wood,
    dark,
):
    """Add a bench whose back is towards the road."""
    path = "/World/Furniture/"
    add_box(stage, f"{path}BenchSeat{n}", (1.7, 0.45, 0.07), wood, (*at, z + 0.45), heading)
    add_box(stage, f"{path}BenchBack{n}", (1.7, 0.06, 0.45), wood, (*(at - away * 0.2), z + 0.75), heading)
    for e in (-0.75, 0.75):
        leg = f"{path}BenchLeg{n}_{int(e > 0)}"
        add_box(stage, leg, (0.06, 0.42, 0.45), dark, (*(at + along * e), z + 0.22), heading)


def _add_bus_shelter(
    stage: Usd.Stage,
    n: int,
    at: np.ndarray,
    z: float,
    heading: float,
    along: np.ndarray,
    away: np.ndarray,
    dark,
    steel,
    glass,
):
    """Add a bus shelter with a roof, a back and two sides of glass."""
    path = "/World/Furniture/"
    add_box(stage, f"{path}ShelRoof{n}", (3.6, 1.5, 0.08), dark, (*at, z + 2.45), heading)
    add_box(stage, f"{path}ShelBack{n}", (3.5, 0.03, 2.0), glass, (*(at + away * 0.7), z + 1.25), heading)
    for e in (-1.75, 1.75):
        post = (*(at + along * e + away * 0.7), z + 1.22)
        add_box(stage, f"{path}ShelPost{n}_{int(e > 0)}", (0.07, 0.07, 2.45), steel, post, heading)
        wall = (*(at + along * e), z + 1.2)
        add_box(stage, f"{path}ShelSide{n}_{int(e > 0)}", (0.03, 1.3, 1.9), glass, wall, heading)


def _add_speed_limits(
    stage: Usd.Stage,
    road: CityRoad,
    first: float,
    last: float,
    streets: list[float],
    materials: Materials,
    condition: RainCondition,
):
    """Add a speed limit sign every 180 m, away from the cross streets."""
    for i, s in enumerate(np.arange(math.ceil(first / 180.0) * 180.0 + 40.0, last + 100.0, 180.0)):
        if not road.near_cross_street(float(s), 20, streets) and s < road.s[-1] - 5:
            path = f"/World/Furniture/Speed{i}"
            image = "sign_speed_35.png"
            add_sign(stage, path, road, float(s), -10.4, image, False, materials, condition)
