"""Trees, street furniture, parked cars, and the cones and barricades of some scenes."""

import math
from collections.abc import Callable

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from smokedrive.scenes.actors import Obstacle
from smokedrive.scenes.city_layout import PARKED, CityLayout, Thing
from smokedrive.scenes.city_streets import KERB_HEIGHT
from smokedrive.sim.city.materials import Materials
from smokedrive.sim.city.models import Model
from smokedrive.sim.city.polygons import Polygons
from smokedrive.sim.road_users import load_vehicle, stand_on_ground
from smokedrive.sim.usd import add_box, bind, pbr_shader, scatter

TREE = "jacaranda_tree"
FURNITURE = {
    "lamp": "street_lamp_01",
    "hydrant": "fire_hydrant",
    "can": "metal_trash_can",
    "cabinet_small": "utility_box_01",
    "cabinet_large": "utility_box_02",
    "planter": "planter_box_02",
    "bag": "trashbag",
    "bench": "modular_street_seating",
    "manhole": "water_manhole_cover",
}
# Some files hold several versions of a model, of which we use one.
VERSION = {"hydrant": lambda name: "aged" in name, "can": lambda name: name == "metal_trash_can"}


def add_street_side(stage: Usd.Stage, layout: CityLayout, materials: Materials):
    """Add trees and street furniture."""
    kinds = list(FURNITURE)
    paths = [
        Model(FURNITURE[kind]).load_at_origin(
            stage, f"/World/Street/Furniture/{kind}", VERSION.get(kind, lambda name: True)
        )
        for kind in kinds
    ]
    _scatter_things(stage, "/World/Street/Furniture", paths, kinds, layout.furniture, KERB_HEIGHT)
    _scatter_things(stage, "/World/Street/Manholes", paths, kinds, layout.manholes, 0.0)
    add_trees(stage, layout, materials)


def _scatter_things(stage: Usd.Stage, path: str, models: list, kinds: list[str], things: list[Thing], z: float):
    """Place many things at one height."""
    which = np.array([kinds.index(thing.kind) for thing in things])
    positions = np.array([(thing.x, thing.y, z) for thing in things])
    scatter(stage, path, models, which, positions, np.ones(len(things)), np.array([thing.yaw for thing in things]))


def add_trees(stage: Usd.Stage, layout: CityLayout, materials: Materials):
    """Add the trees and the soil around them."""
    model = Model(TREE)
    path = model.load(stage, "/World/Street/Trees/Tree")
    height = model.size()[1][2]
    positions = np.array([(tree.x, tree.y, KERB_HEIGHT) for tree in layout.trees])
    scales = np.array([tree.height / height for tree in layout.trees])
    yaws = np.array([tree.yaw for tree in layout.trees])
    scatter(stage, "/World/Street/Trees", [path], np.zeros(len(yaws)), positions, scales, yaws)
    cut_out_leaves(stage, model, path)

    soil = Polygons(1.2)
    for pit in layout.tree_pits:
        soil.add_box((pit.x, pit.y), pit.along, pit.length, pit.width, KERB_HEIGHT, KERB_HEIGHT + 0.012)
    soil.create(stage, "/World/Street/TreePits", materials.soil)


def cut_out_leaves(stage: Usd.Stage, model: Model, path: Sdf.Path):
    """Give a tree leaves with holes instead of half-transparent ones.

    Half-transparent leaves have no distance, so smoke would hide them.
    """
    leaves = f"{path}/Body/_materials/{model.name}_leaves"
    shader = pbr_shader(
        stage,
        f"{leaves}/Cutout",
        raw=(),
        diffuse_texture=model.image("*leaves_diff_*"),
        normalmap_texture=model.image("*leaves_nor_gl_*"),
        enable_opacity=True,
        enable_opacity_texture=True,
        opacity_texture=model.image("*leaves_alpha_*"),
        opacity_threshold=0.45,
        opacity_mode=1,
        reflection_roughness_constant=0.55,
        specular_level=0.35,
        albedo_brightness=0.55,
    )
    UsdShade.Material(stage.OverridePrim(leaves)).CreateSurfaceOutput("mdl").ConnectToSource(shader)


def add_parked_cars(stage: Usd.Stage, layout: CityLayout, update: Callable):
    """Add the parked cars."""
    root, models = "/World/Street/Parked", list(PARKED)
    for model in models:
        UsdGeom.Xform.Define(stage, f"{root}/{model}")
        load_vehicle(stage, f"{root}/{model}", model)
    for _ in range(12):
        update()
    for model in models:
        stand_on_ground(stage, f"{root}/{model}", model)
    _scatter_things(stage, root, [Sdf.Path(f"{root}/{model}") for model in models], models, layout.parked, 0.0)


# ---- cones and barricades ----


def add_obstacle(stage: Usd.Stage, obstacle: Obstacle, materials: Materials):
    """Add something that stands in our way."""
    {"cone": _add_cone, "barricade": _add_barricade}[obstacle.kind](
        stage, f"/World/Obstacles/{obstacle.name}", obstacle, materials
    )


def _add_cone(stage: Usd.Stage, path: str, cone: Obstacle, materials: Materials):
    """Add a traffic cone."""
    add_box(stage, f"{path}/Base", (cone.length, cone.width, 0.08), materials.dark, (cone.x, cone.y, 0.04))
    body = UsdGeom.Cone.Define(stage, f"{path}/Body")
    body.CreateHeightAttr(0.75)
    body.CreateRadiusAttr(0.22)
    body.AddTranslateOp().Set(Gf.Vec3d(cone.x, cone.y, 0.455))
    bind(stage, f"{path}/Body", materials.orange)
    add_box(stage, f"{path}/Band", (0.30, 0.30, 0.11), materials.white, (cone.x, cone.y, 0.43))


def _add_barricade(stage: Usd.Stage, path: str, barricade: Obstacle, materials: Materials):
    """Add a barricade with two striped rails."""
    cos, sin = math.cos(barricade.yaw), math.sin(barricade.yaw)

    def box(name: str, along: float, z: float, size: tuple, material: UsdShade.Material, yaw: float = 0.0):
        """Add one part, some way along the barricade."""
        position = barricade.x + along * cos, barricade.y + along * sin, z
        add_box(stage, f"{path}/{name}", size, material, position, yaw)

    for rail, z in enumerate((0.48, 0.95)):
        box(f"Rail{rail}", 0.0, z, (barricade.length, 0.10, 0.22), materials.white, barricade.yaw)
        for k, along in enumerate((-1.05, -0.35, 0.35, 1.05)):
            box(f"Stripe{rail}{k}", along, z, (0.34, 0.12, 0.225), materials.orange, barricade.yaw)
    for k, along in enumerate((-1.2, 1.2)):
        box(f"Post{k}", along, 0.52, (0.10, 0.10, 1.04), materials.dark)
        box(f"Foot{k}", along, 0.05, (0.35, 0.55, 0.10), materials.dark)
