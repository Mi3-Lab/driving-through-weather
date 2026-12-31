"""The land, the asphalt with its lines, and the narrow bridge."""

import math

import numpy as np
from pxr import Usd, UsdShade

from smokedrive.scenes.country_road import ROAD_START, SHOULDER_EDGE, CountryRoad
from smokedrive.sim.highway.materials import Materials, image
from smokedrive.sim.highway.road_surface import add_strip
from smokedrive.sim.usd import Strips, add_box, add_boxes, bind

PAVED = 3.6  # from the middle of the road to the edge of the asphalt
NEAR = (SHOULDER_EDGE, 6.4, 9.0, 12.0, 16.0, 22.0, 30.0, 45.0, 60.0, 100.0, 150.0)
FAR = (150.0, 190.0, 240.0, 300.0, 380.0, 480.0, 600.0, 760.0, 960.0, 1200.0)
FAR_INSIDE_BEND = (150.0, 190.0, 240.0, 280.0, 299.7)  # up to the middle of the circle
BRIDGE_WIDTH, RAILING = 4.4, 2.35


class CountryMaterials(Materials):
    """All materials of the country road.

    It borrows only make, textured and plain from the highway's Materials and does not call its __init__, so the other
    methods of that class do not work here.
    """

    def __init__(self, stage: Usd.Stage, dry: bool):
        """Make the materials. The land is dry, with bare soil, or a green savanna."""
        self.stage = stage
        kind = "desert" if dry else "savanna"
        self.land = self._ground("Land", kind, 0.95, albedo_brightness=0.80, specular_level=0.2)
        self.gravel = self._ground("Gravel", "gravel", 0.9, albedo_brightness=0.95, specular_level=0.25)
        self.rock = self._ground("Rock", "gravel", 0.95, bumps=2.0, albedo_brightness=0.62)
        self.road = self.make(
            "Road",
            diffuse_texture=image("road_rural_albedo.png"),
            normalmap_texture=image("road_rural_normal.png"),
            reflectionroughness_texture=image("road_rural_rough.png"),
            reflection_roughness_texture_influence=0.4,
            albedo_brightness=0.78,
            specular_level=0.2,
            bump_factor=0.35,
        )
        self.steel = self.textured("Steel", "steel_galv.png", 0.45, metallic_constant=0.85, albedo_brightness=0.9)
        self.wood = self.textured("Wood", "post_wood.png", 0.9, albedo_brightness=0.7)
        self.white_line = self.plain("WhiteLine", (0.80, 0.80, 0.74), 0.7)
        self.yellow_line = self.plain("YellowLine", (0.85, 0.58, 0.08), 0.7)
        self.white = self.plain("White", (0.84, 0.84, 0.76), 0.85)
        self.yellow = self.plain("Yellow", (0.92, 0.61, 0.06), 0.85)
        self.orange = self.plain("Orange", (0.86, 0.22, 0.025), 0.85)
        self.cone = self.plain("Cone", (0.95, 0.21, 0.025), 0.5)
        self.dark = self.plain("Dark", (0.035, 0.04, 0.045), 0.85)
        self.metal = self.plain("Metal", (0.24, 0.25, 0.24), 0.85)
        self.concrete = self.plain("Concrete", (0.48, 0.47, 0.43), 0.85)

    def _ground(self, name: str, kind: str, roughness: float, bumps: float = 1.0, **inputs) -> UsdShade.Material:
        """Make a material from one of the images of soil and gravel."""
        normals = image(f"ground_{kind}_normal.png")
        file = f"ground_{kind}_albedo.png"
        return self.textured(name, file, roughness, normalmap_texture=normals, bump_factor=bumps, **inputs)


def add_surface(stage: Usd.Stage, road: CountryRoad, materials: CountryMaterials):
    """Add the land, the road and the bridge."""
    _add_land(stage, road, materials.land)
    spans = [(ROAD_START, road.end)]
    if road.bridge:
        spans = [(ROAD_START, road.bridge[0]), (road.bridge[1], road.end)]
        _add_bridge(stage, road, materials)
    for k, (first, last) in enumerate(spans):
        s = np.arange(first, last + 0.1, 2.0)
        height = road.centre_line(s)[2][:, None]
        for side in (-1, 1):  # gravel that reaches under the edge of the land
            edges = side * np.array([4.5, 5.4])
            add_strip(stage, f"/World/Road/Edge{k}_{side + 1}", road, s, edges, materials.gravel, height - 0.03)
        shoulders = [-SHOULDER_EDGE, SHOULDER_EDGE]
        add_strip(stage, f"/World/Road/Shoulder{k}", road, s, shoulders, materials.gravel, height - 0.015)
        lanes = [-PAVED, 0.0, PAVED]
        add_strip(stage, f"/World/Road/Asphalt{k}", road, s, lanes, materials.road, height, on_image=_on_road_image)
        _add_lines(stage, f"/World/Road/Lines{k}", road, s, materials)


def _on_road_image(s: np.ndarray, lateral: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lay one lane of the image over each half of the road, so that the lines in the image do not show."""
    return (1.48 + 3.05 * np.abs(lateral) / PAVED) / 11.52, s / 87.78


def _add_land(stage: Usd.Stage, road: CountryRoad, material: UsdShade.Material):
    """Add the land on both sides, to the horizon."""

    def add(name: str, s: np.ndarray, laterals: np.ndarray, tile: float):
        """Add one piece of land."""
        add_strip(stage, f"/World/Land/{name}", road, s, laterals, material, tile=tile)

    near, far = np.array(NEAR), np.array(FAR)
    everywhere = np.linspace(road.s[0], road.s[-1], 190) if road.bend else np.arange(ROAD_START, road.end + 0.1, 10.0)
    for side in (-1, 1):
        add(f"Near{side + 1}", np.arange(ROAD_START, road.end + 0.1, 2.0), side * near, 32.0)
        inside = road.bend and side > 0
        add(f"Far{side + 1}", everywhere, np.array(FAR_INSIDE_BEND) if inside else side * far, 41.0)
        if road.bend:  # where the road ends, the land goes on around the circle
            for k, (first, last) in enumerate(((road.s[0], ROAD_START), (road.end, road.s[-1]))):
                s = np.linspace(first, last, int((last - first) / 5.0) + 2)
                add(f"Around{k}_{side + 1}", s, side * np.concatenate([[0.0], near]), 41.0)


def _add_lines(stage: Usd.Stage, path: str, road: CountryRoad, s: np.ndarray, materials: CountryMaterials):
    """Paint white lines at the edges and a broken yellow line in the middle."""

    def line(strips: Strips, along: np.ndarray, middle: float, up: float):
        """Add one line, 14 cm wide."""
        sides = [np.stack(road.pose(along, middle + offset)[:3], 1) + [0.0, 0.0, up] for offset in (0.07, -0.07)]
        strips.add(*sides)

    edges, dashes = Strips(), Strips()
    for lateral in (-3.42, 3.42):
        line(edges, s, lateral, 0.015)
    # A dash of 3 m every 12 m, everywhere in step with the one 100 m behind our car.
    first = -100.0 + 12.0 * math.ceil((s[0] + 100.0) / 12.0)
    for start in np.arange(first, s[-1] - 3.0, 12.0):
        line(dashes, np.array([start, start + 1.5, start + 3.0]), 0.0, 0.018)
    for name, strips, material in (("Edges", edges, materials.white_line), ("Middle", dashes, materials.yellow_line)):
        strips.create(stage, f"{path}{name}")
        bind(stage, f"{path}{name}", material)


def _add_bridge(stage: Usd.Stage, road: CountryRoad, materials: CountryMaterials):
    """Add a one-lane bridge with railings."""
    start, end = road.bridge
    middle, length, root = (start + end) / 2, end - start, "/World/Bridge"
    add_box(stage, f"{root}/Deck", (length, BRIDGE_WIDTH, 0.6), materials.concrete, (middle, 0.0, -0.3))
    s, half = np.arange(start, end + 0.1, 2.0), BRIDGE_WIDTH / 2
    height = np.full((len(s), 1), 0.01)
    add_strip(stage, f"{root}/Asphalt", road, s, [-half, 0.0, half], materials.road, height, on_image=_on_road_image)
    for x in (middle - 15.0, middle, middle + 15.0):
        add_box(stage, f"{root}/Pier{round(x)}", (1.2, 3.6, 4.8), materials.concrete, (x, 0.0, -2.7))
    for side in (-1, 1):
        for name, up in (("Middle", 0.55), ("Top", 1.05)):
            size, place = (length, 0.12, 0.12), (middle, side * RAILING, up)
            add_box(stage, f"{root}/Rail{name}{side + 1}", size, materials.metal, place)
        x = np.arange(start, end + 0.1, 5.0)
        for name, size, material in (
            ("Posts", (0.14, 0.14, 1.10), materials.metal),
            ("Markers", (0.30, 0.30, 0.90), materials.yellow),
        ):
            places = np.stack([x, np.full_like(x, side * RAILING), np.full_like(x, size[2] / 2)], 1)
            add_boxes(stage, f"{root}/{name}{side + 1}", material, places, size, 0.0)
