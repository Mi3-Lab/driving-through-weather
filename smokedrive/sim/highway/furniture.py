"""Everything that was built along the highway: posts, fences, guardrails, signs, sound walls and the overpass."""

import math

import numpy as np
from pxr import Usd, UsdGeom, UsdShade

from smokedrive.scenes.highway import HighwayScene
from smokedrive.scenes.highway_road import COLUMN_RADIUS, CULVERT, LANE_WIDTH, PIER_COLUMNS, HighwayRoad
from smokedrive.sim.highway.materials import Materials
from smokedrive.sim.highway.road_surface import Stretch, add_profile
from smokedrive.sim.usd import add_box, add_boxes, add_cylinder, create_mesh

SIDES = {"Right": -1.0, "Left": 1.0}
UP = np.array([0.0, 0.0, 1.0])
CLEARANCE = 5.6  # metres under the overpass


def add_furniture(
    stage: Usd.Stage, scene: HighwayScene, stretch: Stretch, materials: Materials, rng: np.random.Generator
):
    """Add everything along the road."""
    road, start, edge = scene.road, scene.ego_start, scene.road.paved_edge
    add_edge_posts(stage, road, stretch, materials)
    valley, walled = road.landscape_name == "valley", road.section.wall is not None
    if not walled:
        add_fences(stage, road, stretch, materials, edge + (22.0 if valley else 26.0), rng)
        for name, side in SIDES.items():
            add_guardrail(stage, name, road, start + CULVERT[0], start + CULVERT[1], side, materials)

    def sign(name: str, ahead: float, beside: float, file: str, size: tuple, bottom: float, **kwargs):
        """Add a sign next to the road."""
        add_sign(stage, name, road, start + ahead, beside, file, size, bottom, materials, **kwargs)

    exit_sign, exit_height = ("sign_exit_b.png", 2.45) if valley else ("sign_exit_a.png", 1.95)
    sign("Exit", 118.0, -(edge + 7.5), exit_sign, (3.9, exit_height), 2.2)
    sign("SpeedLimit", 372.0, -(edge + 4.2), "sign_speed_65.png", (1.22, 1.52), 2.1, posts=1)
    sign("Mile", 236.0, -(edge + 2.6), "sign_mile.png", (0.30, 1.22), 1.2, posts=1)
    sign("OtherDistances", 262.0, edge + 7.5, "sign_dist.png", (3.9, 1.95), 2.2, for_us=False)
    sign("OtherSpeedLimit", 61.0, edge + 4.2, "sign_speed_65.png", (1.22, 1.52), 2.1, for_us=False, posts=1)
    if walled:
        add_sound_walls(stage, road, stretch, materials)
    if road.overpass_s is not None:
        add_overpass(stage, road, materials)


def on_ground(road: HighwayRoad, s: np.ndarray, lateral: float | np.ndarray, up: float) -> tuple:
    """Get points above the ground next to the road, and the direction of the road there."""
    x, y, _, heading = road.pose(s, lateral)
    return np.stack([x, y, road.ground_height(s, lateral) + up], 1), heading


def add_edge_posts(stage: Usd.Stage, road: HighwayRoad, stretch: Stretch, materials: Materials):
    """Add white posts with reflectors along both edges, 48 m apart."""
    s = np.arange(math.ceil(stretch.start / 48.0) * 48.0, stretch.end + 700.0, 48.0)
    s = s[s < road.s[-1] - 5]
    for name, side in SIDES.items():
        lateral = side * (road.paved_edge + 0.75)
        for part, material, up, size in (
            ("Posts", materials.white, 0.55, (0.012, 0.09, 1.10)),
            ("Reflectors", materials.reflector, 0.98, (0.016, 0.075, 0.12)),
        ):
            points, heading = on_ground(road, s, lateral, up)
            add_boxes(stage, f"/World/Furniture/Edge{part}{name}", material, points, size, heading)


def add_fences(
    stage: Usd.Stage,
    road: HighwayRoad,
    stretch: Stretch,
    materials: Materials,
    distance: float,
    rng: np.random.Generator,
):
    """Add fences along both sides: steel posts, and a thicker wooden one every 8th."""
    s = np.arange(stretch.start, min(stretch.end + 500.0, road.s[-1] - 5), 3.6)
    wooden = np.arange(len(s)) % 8 == 0
    for name, side in SIDES.items():
        lateral = side * distance + rng.normal(0, 0.05, len(s))
        for part, which, material, up, size in (
            ("Steel", ~wooden, materials.fence_post, 0.62, (0.035, 0.035, 1.30)),
            ("Wood", wooden, materials.wood, 0.68, (0.13, 0.13, 1.42)),
        ):
            points, heading = on_ground(road, s[which], lateral[which], up)
            add_boxes(stage, f"/World/Furniture/Fence{part}{name}", material, points, size, heading)


def add_guardrail(
    stage: Usd.Stage, name: str, road: HighwayRoad, first: float, last: float, side: float, materials: Materials
):
    """Add a steel guardrail on wooden posts."""
    s = np.arange(first, last + 0.1, 1.905)
    face = road.guardrail_offset
    base = road.ground_height(s, side * (face + 0.05)) + 0.06
    beam = [(0.0, 0.46), (-0.075, 0.51), (-0.02, 0.56), (-0.075, 0.61), (0.0, 0.66), (0.0, 0.46)]
    root = f"/World/Guardrails/{name}"
    add_profile(stage, f"{root}Beam", road, s, side * face, beam, materials.steel, height=base, tile=1.0, side=side)
    for part, behind, up, size in (
        ("Posts", 0.11, 0.30, (0.15, 0.20, 0.80)),
        ("Blocks", 0.05, 0.56, (0.15, 0.12, 0.30)),
    ):
        x, y, _, heading = road.pose(s, side * (face + behind))
        add_boxes(stage, f"{root}{part}", materials.wood, np.stack([x, y, base + up], 1), size, heading)


def add_sign(
    stage: Usd.Stage,
    name: str,
    road: HighwayRoad,
    s: float,
    lateral: float,
    picture: str,
    size: tuple[float, float],
    bottom: float,
    materials: Materials,
    for_us: bool = True,
    posts: int = 2,
):
    """Add a sign that faces us or the traffic on the other side."""
    width, height = size
    x, y, _, heading = (float(v) for v in road.pose(s, lateral))
    ground = float(road.ground_height(s, lateral))
    top = ground + bottom + height
    ahead = np.array([math.cos(heading), math.sin(heading), 0.0]) * (1.0 if for_us else -1.0)
    across = np.array([ahead[1], -ahead[0], 0.0])  # from left to right for those who read it
    root = f"/World/Furniture/Sign{name}"
    for k in range(posts):
        post = np.array([x, y, 0.0]) + across * (k - (posts - 1) / 2) * width * 0.6 + ahead * 0.06
        foot = road.surface_z(post[0], post[1])
        place = post[0], post[1], (top + foot) / 2
        add_box(stage, f"{root}/Post{k}", (0.10, 0.07, top - foot), materials.steel, place, heading)
    middle = np.array([x, y, ground + bottom + height / 2])
    face = materials.textured(f"Sign{name}", picture, 0.45, specular_level=0.5)
    add_panel(stage, f"{root}/Face", middle - ahead * 0.03, across * width, height, face)
    add_panel(stage, f"{root}/Back", middle - ahead * 0.005, -across * width, height, materials.sign_back)


def add_panel(
    stage: Usd.Stage,
    path: str,
    middle: np.ndarray,
    across: np.ndarray,
    height: float,
    material: UsdShade.Material,
    double_sided: bool = False,
) -> UsdGeom.Mesh:
    """Add an upright rectangle with an image on it. `across` goes from its left to its right edge."""
    left, right, half = middle - across / 2, middle + across / 2, UP * height / 2
    corners = np.array([left - half, right - half, right + half, left + half])
    st = np.array([(0, 0), (1, 0), (1, 1), (0, 1)])
    return create_mesh(stage, path, corners, [[0, 1, 2, 3]], material, st=st, double_sided=double_sided)


def add_sound_walls(stage: Usd.Stage, road: HighwayRoad, stretch: Stretch, materials: Materials):
    """Add sound walls on both sides. Their height changes every 61 m."""
    s = np.arange(stretch.start, min(stretch.end + 900.0, road.s[-1] - 5), 3.05)
    pillars, n, k = np.arange(len(s)) % 2 == 0, len(s), np.arange(len(s) - 1)
    for name, side in SIDES.items():
        lateral = side * road.section.wall
        foot = road.ground_height(s, lateral) - 0.3
        height = 4.9 + 0.6 * (np.floor(s / 61.0 + (0.3 if side > 0 else 0.0)) % 2)
        for face, offset in (("Front", -0.13), ("Back", 0.13)):
            x, y, _, _ = road.pose(s, lateral + side * offset)
            points = np.concatenate([np.stack([x, y, foot], 1), np.stack([x, y, foot + height], 1)])
            st = np.stack([np.tile(s, 2), np.concatenate([np.zeros(n), height + 0.3])], 1) / 6.4
            faces = np.stack([k, k + 1, k + 1 + n, k + n], 1)
            create_mesh(stage, f"/World/Walls/{face}{name}", points, faces, materials.wall, st=st)
        x, y, _, heading = road.pose(s, lateral)
        caps = np.stack([x, y, foot + height + 0.06], 1)
        add_boxes(stage, f"/World/Walls/Caps{name}", materials.wall_cap, caps, (3.12, 0.40, 0.14), heading)
        middles = np.stack([x, y, foot + (height + 0.2) / 2], 1)[pillars]
        sizes = np.stack([np.full(n, 0.46), np.full(n, 0.46), height + 0.2], 1)[pillars]
        add_boxes(stage, f"/World/Walls/Pillars{name}", materials.wall_cap, middles, sizes, heading[pillars])


def add_overpass(stage: Usd.Stage, road: HighwayRoad, materials: Materials):
    """Add a bridge over the highway: a deck on girders, on three rows of columns, with a sign for us."""
    s, concrete, root = road.overpass_s, materials.bridge, "/World/Bridge"
    x, y, z, heading = (float(v) for v in road.pose(s, 0.0))
    ahead = np.array([math.cos(heading), math.sin(heading)])
    bottom, length = z + CLEARANCE, 2 * (road.paved_edge + 34.0)

    def add_beam(name: str, offset: float, up: float, width: float, height: float):
        """Add a box across the whole highway."""
        place = *(np.array([x, y]) + ahead * offset), bottom + up
        add_box(stage, f"{root}/{name}", (width, length, height), concrete, place, heading)

    add_beam("Deck", 0.0, 1.75, 13.0, 0.28)
    for k, offset in enumerate((-4.6, -2.3, 0.0, 2.3, 4.6)):
        add_beam(f"Girder{k}", offset, 0.80, 0.62, 1.55)
    for k, offset in enumerate((-6.35, 6.35)):
        add_beam(f"Parapet{k}", offset, 2.35, 0.30, 0.95)
    for row, lateral in enumerate(road.pier_offsets()):
        px, py, _, _ = (float(v) for v in road.pose(s, lateral))
        foot, top = float(road.ground_height(s, lateral)) - 0.6, bottom - 1.0
        add_box(stage, f"{root}/Cap{row}", (11.6, 1.3, 1.1), concrete, (px, py, bottom - 0.52), heading)
        for k, offset in enumerate(PIER_COLUMNS):
            place = *(np.array([px, py]) + ahead * offset), (top + foot) / 2
            add_cylinder(stage, f"{root}/Column{row}_{k}", COLUMN_RADIUS, top - foot, concrete, place)

    middle_of_lanes = -(road.first_line + road.section.lanes * LANE_WIDTH / 2)
    x, y, _, _ = (float(v) for v in road.pose(s - 6.62, middle_of_lanes))
    across = np.array([ahead[1], -ahead[0], 0.0]) * 5.2
    face = materials.textured("SignBridge", "sign_dist.png", 0.45)
    add_panel(stage, f"{root}/Sign", np.array([x, y, bottom + 1.55]), across, 2.6, face, double_sided=True)
