"""The buildings of the city street, their shop signs, the far skyline and the cars in the parking lots."""

import math
from collections.abc import Callable

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdShade

from smokedrive.scenes.rain_road import CityRoad
from smokedrive.sim.rain.materials import Materials, material, texture
from smokedrive.sim.road_users import load_vehicle
from smokedrive.sim.usd import add_box, add_cylinder, create_mesh
from smokedrive.weather.rain_conditions import RainCondition

FACADE_HEIGHTS = [9.5, 9.5, 11.4, 15.0, 9.0, 9.0]  # one per image of a front
FRONT = 12.8  # offset of the outer edge of the sidewalk, from which buildings stand back
AWNINGS = ((0.30, 0.05, 0.04), (0.04, 0.12, 0.25), (0.05, 0.20, 0.10), (0.16, 0.16, 0.17))
PARKED_MODELS = ("range_rover", "jeep")
MOST_PARKED = 14


def building_materials(stage: Usd.Stage, materials: Materials, condition: RainCondition) -> dict:
    """Make the materials of the buildings."""
    wet = condition.wet
    looks = {"roof": materials["roof"], **_front_materials(stage, condition)}
    looks["trim"] = material(
        stage,
        "Trim",
        diffuse_color_constant=(0.30, 0.295, 0.285) if wet else (0.42, 0.41, 0.39),
        reflection_roughness_constant=0.3 if wet else 0.75,
    )
    looks["plant"] = material(
        stage,
        "RoofPlant",
        diffuse_color_constant=(0.34, 0.35, 0.36),
        metallic_constant=0.6,
        reflection_roughness_constant=0.35,
    )
    looks["frame"] = material(
        stage,
        "Frame",
        diffuse_color_constant=(0.05, 0.05, 0.055),
        metallic_constant=0.7,
        reflection_roughness_constant=0.3,
    )
    looks.update(_window_materials(stage, condition))
    for k, colour in enumerate(AWNINGS):
        looks[f"awning{k}"] = material(
            stage, f"Awning{k}", diffuse_color_constant=colour, reflection_roughness_constant=0.25 if wet else 0.7
        )
    return looks


def _front_materials(stage: Usd.Stage, condition: RainCondition) -> dict:
    """Make a material of each image of a front, with its lit windows."""
    looks = {}
    for kind in range(6):
        looks[kind] = material(
            stage,
            f"Facade{kind}",
            diffuse_texture=texture(f"facade_{kind}_albedo.png"),
            reflection_roughness_constant=0.35 if condition.wet else 0.7,
            specular_level=0.4,
            albedo_brightness=0.8 if condition.wet else 1.0,
            enable_emission=True,
            emissive_color_texture=texture(f"facade_{kind}_emissive.png"),
            emissive_color=(1.0, 1.0, 1.0),
            emissive_intensity=25.0 * condition.windows,
        )
    return looks


def _window_materials(stage: Usd.Stage, condition: RainCondition) -> dict:
    """Make the materials of dark and of lit shop windows."""
    dark = material(
        stage,
        "Glass",
        diffuse_color_constant=(0.012, 0.016, 0.018),
        metallic_constant=0.0,
        specular_level=1.0,
        reflection_roughness_constant=0.03,
    )
    brightness = (140.0 if not condition.dim else 800.0 / condition.sensitivity) * (
        1.0 if condition.windows > 0.3 else 0.3
    )
    lit = material(
        stage,
        "GlassLit",
        diffuse_color_constant=(0.03, 0.03, 0.028),
        specular_level=1.0,
        reflection_roughness_constant=0.03,
        enable_emission=True,
        emissive_color=(1.0, 0.86, 0.62),
        emissive_intensity=brightness,
    )
    return {"glass": dark, "glass_lit": lit}


def add_building(
    stage: Usd.Stage,
    path: str,
    road: CityRoad,
    s: float,
    from_centre: float,
    frontage: float,
    depth: float,
    kind: int,
    side: int,
    looks: dict,
    rng: np.random.Generator | None = None,
    height: float | None = None,
):
    """Add a building with its front along the road; with `rng` also parapet, shop windows, awnings and roof plant."""
    height = FACADE_HEIGHTS[kind] if height is None else height
    x, y, _, heading = (float(v) for v in road.pose(s, side * from_centre))
    ground = float(road.ground_height(s, side * from_centre))
    along = np.array([math.cos(heading), math.sin(heading), 0.0])
    away = np.array([-math.sin(heading), math.cos(heading), 0.0]) * side
    base = np.array([x, y, ground - 0.3])
    _add_walls_and_roof(stage, path, base, along * frontage, away * depth, height, looks[kind], looks["roof"])
    if rng is None:
        return

    def box(name: str, size: tuple, look: str, position: tuple):
        """Add a box that is turned like the road."""
        add_box(stage, f"{path}/{name}", size, looks[look], position, heading)

    _add_roof_details(box, base, along, away, frontage, depth, ground + height, rng)
    _add_ground_floor(box, base, along, away, frontage, kind, rng)


def _add_walls_and_roof(
    stage: Usd.Stage,
    path: str,
    base: np.ndarray,
    width: np.ndarray,
    deep: np.ndarray,
    height: float,
    front: UsdShade.Material,
    roof: UsdShade.Material,
):
    """Add the four walls, which carry the image of the front, and the flat roof."""
    corners = [base - width / 2, base + width / 2, base + width / 2 + deep, base - width / 2 + deep]
    points, st, faces = [], [], []
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        k = len(points)
        points += [a, b, b + np.array([0, 0, height + 0.3]), a + np.array([0, 0, height + 0.3])]
        u = float(np.linalg.norm(width if i % 2 == 0 else deep)) / 32.0  # an image of a front covers 32 x 16 m
        st += [(0, -0.3 / 16.0), (u, -0.3 / 16.0), (u, height / 16.0), (0, height / 16.0)]
        faces.append([k, k + 1, k + 2, k + 3])
    create_mesh(stage, f"{path}/Walls", np.array(points), np.array(faces), front, st)
    top = np.array([c + np.array([0, 0, height + 0.3]) for c in corners])
    create_mesh(stage, f"{path}/Roof", top, np.array([[0, 1, 2, 3]]), roof)


def _add_roof_details(
    box: Callable,
    base: np.ndarray,
    along: np.ndarray,
    away: np.ndarray,
    frontage: float,
    depth: float,
    roof: float,
    rng: np.random.Generator,
):
    """Add the parapet around the roof and some machines on it."""
    middle = base + away * depth / 2
    edges = (
        (base, (frontage + 0.5, 0.35, 0.7)),
        (base + away * depth, (frontage + 0.5, 0.35, 0.7)),
        (middle - along * frontage / 2, (0.35, depth + 0.5, 0.7)),
        (middle + along * frontage / 2, (0.35, depth + 0.5, 0.7)),
    )
    for n, (at, size) in enumerate(edges):
        box(f"Parapet{n}", size, "trim", (at[0], at[1], roof + 0.30))
    for n in range(int(rng.integers(2, 5))):
        at = middle + along * rng.uniform(-0.35, 0.35) * frontage + away * rng.uniform(-0.25, 0.3) * depth
        size = (rng.uniform(1.6, 3.2), rng.uniform(1.2, 2.2), rng.uniform(0.9, 1.6))
        box(f"Plant{n}", size, "plant", (at[0], at[1], roof + 0.7))


def _add_ground_floor(
    box: Callable,
    base: np.ndarray,
    along: np.ndarray,
    away: np.ndarray,
    frontage: float,
    kind: int,
    rng: np.random.Generator,
):
    """Add the band above the ground floor, pillars, shop windows, a door and awnings."""
    towards_road = -away
    foot = base + np.array([0, 0, 0.3])
    box("Band", (frontage + 0.1, 0.22, 0.42), "trim", tuple(foot + towards_road * 0.08 + np.array([0, 0, 3.75])))
    bays = max(2, int(round(frontage / rng.uniform(4.6, 6.2))))
    width = frontage / bays
    lit = "glass_lit" if rng.random() < 0.6 else "glass"
    awning = f"awning{int(rng.integers(0, 4))}" if rng.random() < 0.65 else None
    door = int(rng.integers(0, bays))
    for b in range(bays + 1):
        at = foot + along * (-frontage / 2 + b * width) + towards_road * 0.10
        box(f"Pil{b}", (0.5, 0.30, 3.55), "trim", (at[0], at[1], at[2] + 1.78))
    for b in range(bays):
        at = foot + along * (-frontage / 2 + (b + 0.5) * width) + towards_road * 0.05
        x, y, z = at
        if rng.random() < 0.12 and b != door:
            continue  # a bay of blank wall
        box(f"Glass{b}", (width - 0.62, 0.06, 2.55), lit if b != door else "glass", (x, y, z + 1.75))
        box(f"Sill{b}", (width - 0.5, 0.16, 0.45), "trim", (x, y, z + 0.22))
        box(f"Mull{b}", (0.06, 0.10, 2.55), "frame", (x, y, z + 1.75))
        box(f"Head{b}", (width - 0.5, 0.12, 0.10), "frame", (x, y, z + 3.05))
        if b == door:
            box("Door", (1.9, 0.10, 2.3), "frame", (x, y, z + 1.15))
        if awning is not None and (b + kind) % 3 != 2:
            front = at + towards_road * 0.75
            box(f"Awning{b}", (width - 0.4, 1.5, 0.10), awning, (front[0], front[1], z + 3.25))
            edge = (front[0] + towards_road[0] * 0.75, front[1] + towards_road[1] * 0.75, z + 3.05)
            box(f"AwnFace{b}", (width - 0.4, 0.06, 0.45), awning, edge)


def add_frontages(
    stage: Usd.Stage,
    road: CityRoad,
    first: float,
    last: float,
    streets: list[float],
    materials: Materials,
    looks: dict,
    condition: RainCondition,
    rng: np.random.Generator,
) -> list[tuple]:
    """Line both sides with buildings and shop signs; get (distance, frontage, setback, side) of each building."""
    # the order of the random numbers decides what every building looks like
    built = []
    n = 0
    for name, side in (("L", 1), ("R", -1)):
        s = first - 60.0 + rng.uniform(0, 20)
        while s < last + 260.0:
            frontage = float(rng.uniform(26.0, 58.0))
            middle = s + frontage / 2
            gap = float(rng.uniform(5.0, 16.0))
            clear = not any(abs(middle - c) <= frontage / 2 + road.cross_half_width + 14 for c in streets)
            if clear and frontage / 2 < middle < road.s[-1] - frontage:
                kind = int(rng.integers(0, 6))
                setback = float(rng.choice([6.0, 10.0, 19.0, 27.0], p=[0.25, 0.3, 0.3, 0.15]))
                depth = float(rng.uniform(16, 34))
                path = f"/World/Buildings/B{name}{n}"
                add_building(stage, path, road, middle, FRONT + setback, frontage, depth, kind, side, looks, rng=rng)
                built.append((middle, frontage, setback, side))
                if kind >= 4 or rng.random() < 0.4:
                    image = f"shop_sign_{int(rng.integers(0, 8))}.png"
                    at = middle - frontage / 2 + 2.0
                    add_shop_sign(stage, f"{name}{n}", road, at, side, image, materials, condition)
                n += 1
            s += frontage + gap
    return built


def add_shop_sign(
    stage: Usd.Stage,
    name: str,
    road: CityRoad,
    s: float,
    side: int,
    image: str,
    materials: Materials,
    condition: RainCondition,
):
    """Put a shop sign on a pole near the sidewalk, readable from both directions and lit when it is dark."""
    x, y, z, heading = (float(v) for v in road.pose(s, side * 14.6))
    z += road.kerb_height
    add_cylinder(stage, f"/World/Buildings/SignPole{name}", 0.09, 5.2, materials["steel"], (x, y, z + 2.6))
    look = material(
        stage,
        f"Shop{name}",
        diffuse_texture=texture(image),
        enable_emission=True,
        emissive_color_texture=texture(image),
        emissive_color=(1.0, 1.0, 1.0),
        emissive_intensity=(45.0 if condition.night else 150.0) * condition.windows,
        reflection_roughness_constant=0.3,
    )
    along = np.array([math.cos(heading), math.sin(heading), 0.0])
    across = np.array([-math.sin(heading), math.cos(heading), 0.0])
    half_height = np.array([0, 0, 0.4])
    for face, sign in (("a", 1), ("b", -1)):
        middle = np.array([x, y, z + 5.2]) + sign * 0.08 * along
        half_width = sign * across * 1.6
        points = [
            middle - half_width - half_height,
            middle + half_width - half_height,
            middle + half_width + half_height,
            middle - half_width + half_height,
        ]
        st = [(1, 0), (0, 0), (0, 1), (1, 1)] if sign > 0 else [(0, 0), (1, 0), (1, 1), (0, 1)]
        path = f"/World/Buildings/Sign{name}{face}"
        create_mesh(stage, path, np.array(points), np.array([[0, 1, 2, 3]]), look, st, double_sided=False)


def add_skyline(
    stage: Usd.Stage,
    road: CityRoad,
    first: float,
    last: float,
    streets: list[float],
    looks: dict,
    rng: np.random.Generator,
):
    """Add rows of larger blocks behind the street, so that nothing ends in an empty plane."""
    rows = ((62.0, 85.0, 9.0, 18.0, 46.0), (120.0, 170.0, 12.0, 30.0, 70.0), (230.0, 330.0, 20.0, 62.0, 95.0))
    n = 0
    for row, (near, far, low, high, step) in enumerate(rows):
        for side in (1, -1):
            for at in np.arange(first - 150.0, last + 520.0, step):
                s = float(np.clip(at + rng.uniform(-10, 10), 30.0, road.s[-1] - 40.0))
                if rng.random() < 0.18 or any(abs(s - c) < 16 for c in streets):
                    continue
                frontage = float(rng.uniform(0.45, 0.85) * step)
                from_centre = float(rng.uniform(near, far))
                depth = float(rng.uniform(14, 30))
                kind = int(rng.choice([2, 3, 3, 0, 4]))
                height = float(rng.uniform(low, high))
                path = f"/World/Buildings/Far{row}_{n}"
                add_building(stage, path, road, s, from_centre, frontage, depth, kind, side, looks, height=height)
                n += 1


def add_parked_cars(
    stage: Usd.Stage, road: CityRoad, first: float, last: float, built: list[tuple], rng: np.random.Generator
) -> list[tuple]:
    """Park cars in front of the buildings that stand far back.

    The models load later, so `settle_parked_cars` puts them down. Returns (path, x, y, z, yaw) of each car.
    """
    parked = []
    for middle, frontage, setback, side in built:
        if setback < 18.0 or not first - 20 < middle < last + 120:
            continue
        for s in np.arange(middle - frontage / 2 + 3.0, middle + frontage / 2 - 3.0, 2.75):
            if rng.random() > 0.42 or len(parked) >= MOST_PARKED:
                continue
            lateral = side * (FRONT + setback - 3.6)
            x, y, _, heading = (float(v) for v in road.pose(float(s), lateral))
            z = float(road.ground_height(float(s), lateral))
            path = f"/World/Parked/P{len(parked)}"
            UsdGeom.Xform.Define(stage, path)
            load_vehicle(stage, path, PARKED_MODELS[int(rng.integers(0, len(PARKED_MODELS)))])
            yaw = heading + math.pi / 2 * side + (math.pi if rng.random() < 0.3 else 0.0)
            parked.append((path, x, y, z, yaw))
    return parked


def settle_parked_cars(stage: Usd.Stage, parked: list[tuple]):
    """Turn each parked car along its place and put it on the ground; needs the models to be loaded."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], useExtentsHint=False)
    for path, x, y, z, yaw in parked:
        parent, body = stage.GetPrimAtPath(path), stage.GetPrimAtPath(f"{path}/Body")
        bounds = cache.ComputeRelativeBound(body, parent).ComputeAlignedRange()
        low, high = np.array(bounds.GetMin()), np.array(bounds.GetMax())
        if not np.all(np.isfinite(low)) or not 2 <= (high - low).max() <= 12:
            raise ValueError(f"the model of the parked car at {path} did not load")
        xform = UsdGeom.Xformable(body)
        xform.AddTranslateOp(opSuffix="ground").Set(Gf.Vec3d(0.0, 0.0, float(-low[2])))
        if high[1] - low[1] > high[0] - low[0]:
            xform.AddRotateZOp(opSuffix="along").Set(90.0)
        pose = Gf.Matrix4d(1).SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(yaw)))
        pose.SetTranslateOnly(Gf.Vec3d(x, y, z))
        UsdGeom.Xformable(parent).MakeMatrixXform().Set(pose)
