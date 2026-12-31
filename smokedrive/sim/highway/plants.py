"""Grass, bushes and trees along the highway. The 3D models come from NVIDIA's asset server."""

import math
from collections.abc import Callable

import numpy as np
from pxr import Usd, UsdGeom, UsdShade

from smokedrive.scenes.highway_road import HighwayRoad
from smokedrive.sim.highway.road_surface import Stretch
from smokedrive.sim.usd import (
    BARK_WORDS,
    FLOAT,
    NVIDIA_ASSETS,
    reference_models,
    scatter,
    shader_name,
    tone,
)

# brightness, desaturation, tint and roughness; the library plants are too green for California in summer
BARK = (0.6, 0.2, (0.95, 0.92, 0.88), None)
LEAVES = (0.85, 0.25, (0.90, 0.95, 0.82), None)
NEEDLES = (1.5, 0.25, (0.90, 0.96, 0.86), None)
BUSHES = (0.85, 0.30, (0.90, 0.94, 0.80), None)
DESERT_BUSHES = (0.8, 0.55, (0.86, 0.90, 0.78), None)
FRUIT_TREES = (0.85, 0.2, (0.88, 0.97, 0.80), None)
POPLARS = (0.85, 0.25, (0.90, 0.95, 0.78), None)
DRY_GRASS = (0.8, 0.6, (1.0, 0.88, 0.58), 0.75)
WOODLAND_GRASS = (0.8, 0.55, (0.95, 0.90, 0.60), 0.75)
CITY_GRASS = (0.9, 0.35, (0.92, 0.95, 0.75), 0.75)

# typical heights in metres
GRASSES = {
    "Grass_Short_A": 0.42,
    "Grass_Short_B": 0.36,
    "Grass_Short_C": 0.30,
    "Switchgrass": 0.95,
    "Prairie_Dropseed": 0.62,
}
OAKS = {"Black_Oak": 1.0, "Shumard_Oak": 1.05, "Sycamore": 0.9, "White_Ash": 0.85}  # times the size given below


class Planter:
    """Plants everything along one highway. All its random numbers come from one generator."""

    def __init__(self, stage: Usd.Stage, road: HighwayRoad, stretch: Stretch, rng: np.random.Generator):
        """Plant what grows in this landscape."""
        self.stage, self.road, self.rng = stage, road, rng
        self.start, self.end, self.edge = stretch.start, stretch.end, road.paved_edge
        self.horizon = min(stretch.end + 900.0, road.s[-1] - 5)
        self.colours = {}
        landscape = road.landscape_name
        if landscape != "soundwall":
            self.grass_along_road(share=0.3 if landscape == "desert" else 1.0)
        plant = {"foothills": self.hills, "canyon": self.hills}.get(landscape) or getattr(self, landscape)
        plant()

    # ---- landscapes ----

    def grass_along_road(self, share: float):
        """Plant grass on the verges and in the median, less of it further out."""
        parts = [
            self.places(self.start, self.end, self.edge + 1.0, self.edge + 15.0, 0.55 * share, crowding=1.25),
            self.places(self.end, min(self.end + 250.0, self.horizon), self.edge + 1.0, self.edge + 9.0, 0.25 * share),
        ]
        if not self.road.section.barrier:
            parts.append(self.places(self.start, self.end, 0.0, self.road.section.median - 0.9, 0.55 * share))
        colours = WOODLAND_GRASS if self.road.landscape_name == "woodland" else DRY_GRASS
        shares = [0.26, 0.26, 0.2, 0.1, 0.18]
        self.plant("Grass", GRASSES, join(parts), (0.7, 1.5), 0.03, colours, shares)

    def grassland(self):
        """Scattered oaks and a few bushes."""
        where = self.places(self.start - 200, self.horizon, self.edge + 34.0, 900.0, 0.00115, 1.5, self.groves(0.35))
        self.plant("Oaks", OAKS, where, (8.0, 15.0), 0.3, LEAVES, [0.4, 0.25, 0.2, 0.15])
        where = self.places(self.start, self.horizon, self.edge + 28.0, 420.0, 0.0009, 1.3)
        self.plant("Bushes", {"Juniper": 1.0, "Barberry": 1.0}, where, (0.8, 2.0), 0.05, BUSHES)

    def desert(self):
        """Low grey-green bushes, no trees."""
        groves = self.groves(0.5, lowest=0.05, usual=0.45)
        where = self.places(self.start - 100, self.horizon, self.edge + 5.0, 520.0, 0.0105, 1.25, groves)
        bushes = {"Juniper": 0.9, "Barberry": 0.75, "Boxwood": 0.6}
        self.plant("Bushes", bushes, where, (0.6, 1.7), 0.06, DESERT_BUSHES, [0.5, 0.3, 0.2])

    def hills(self):
        """Oaks on the slopes, some pines, and bushes in between."""
        groves = self.groves(0.35, usual=0.45)
        density = 0.0034 if self.road.landscape_name == "canyon" else 0.0026
        where = self.places(self.start - 200, self.horizon, self.edge + 22.0, 700.0, density, 1.35, groves)
        self.plant("Oaks", OAKS, where, (6.5, 13.0), 0.35, LEAVES, [0.42, 0.28, 0.12, 0.18])
        where = self.places(self.start - 200, self.horizon, self.edge + 60.0, 700.0, 0.0007, 1.0, groves)
        self.plant("Conifers", {"Yellow_Pine": 15.0, "Douglas_Fir": 13.0}, where, (0.7, 1.25), 0.35, NEEDLES)
        where = self.places(self.start, self.horizon, self.edge + 9.0, 420.0, 0.0062, 1.3, groves)
        self.plant("Bushes", {"Juniper": 1.3, "Barberry": 1.1, "Privet": 1.8}, where, (0.6, 1.6), 0.05, BUSHES)

    def woodland(self):
        """A dense conifer forest with some oaks and bushes at its edge."""
        rng, start = self.rng, self.start - 120
        parts = [
            self.places(start, self.horizon, self.edge + 13.0, self.edge + 42.0, 0.020, 1.25),
            self.places(start, self.horizon, self.edge + 42.0, 330.0, 0.0095),
        ]
        s, lateral = join(parts)
        conifers = {"Yellow_Pine": 27.0, "Douglas_Fir": 31.0, "White_Pine": 25.0}
        which = rng.choice(4, len(s), p=[0.40, 0.30, 0.18, 0.12])  # the last kind is a smaller yellow pine
        size = np.clip(rng.lognormal(0.0, 0.22, len(s)), 0.55, 1.5)
        size = np.where(np.abs(lateral) < self.edge + 22.0, 0.65 * size, size)
        size = np.where(which == 3, 17.0 / 27.0 * size, size)
        self.plant("Conifers", conifers, (s, lateral), size, 0.35, NEEDLES, which=which % 3)
        where = self.places(self.start - 60, self.horizon, self.edge + 12.0, self.edge + 60.0, 0.0042)
        self.plant("Oaks", dict.fromkeys(("Black_Oak", "Shumard_Oak", "White_Ash"), 1.0), where, (7, 14), 0.25, LEAVES)
        where = self.places(self.start, self.end + 300, self.edge + 9.0, self.edge + 40.0, 0.014, 1.4)
        self.plant("Bushes", {"Juniper": 1.5, "Barberry": 1.3, "Rhododendron": 0.9}, where, (0.7, 1.6), 0.05, BUSHES)

    def orchard(self):
        """Blocks of fruit trees with farm lanes between them, and rows of poplars along the fence."""
        rng, first = self.rng, self.start - 60
        for name, side in (("Right", -1.0), ("Left", 1.0)):
            far = min(self.road.usable_width(side), self.edge + 235.0)
            s, away = np.meshgrid(
                np.arange(first, self.horizon, 6.7), np.arange(self.edge + 33.0, far, 5.5), indexing="ij"
            )
            s, away = s.ravel(), away.ravel()
            in_block = (s % 268.0 > 14.0) & ((away - self.edge) % 130.0 > 9.0)
            keep = in_block & (rng.random(len(s)) > 0.035)
            s = s[keep] + rng.normal(0, 0.18, keep.sum())
            lateral = side * (away[keep] + rng.normal(0, 0.18, keep.sum()))
            which = (np.floor(s / 268.0).astype(int) + (side > 0)) % 2
            trees = {"Orange_Tree": 4.3, "Common_Apple": 4.8}
            self.plant(f"Orchard{name}", trees, (s, lateral), (0.85, 1.15), 0.08, FRUIT_TREES, which=which)

            s = np.arange(first, self.horizon, 4.2)
            s = s[np.sin(s / 173.0 + (1.0 if side > 0 else 2.6)) > -0.15]
            s = s[rng.random(len(s)) > 0.14]
            n = len(s)
            s = s + rng.uniform(-0.9, 0.9, n)
            lateral = side * (self.edge + 29.5 + rng.normal(0.0, 0.7, n).clip(-1.4, 1.4))
            height = rng.uniform(12.5, 22.0, n)
            height = height * np.where(rng.random(n) < 0.12, rng.uniform(0.45, 0.7, n), 1.0)
            width = height * rng.uniform(0.7, 1.3, n)
            tilts = rng.normal(0.0, 0.035, (n, 2)).clip(-0.08, 0.08)
            size = np.stack([width, width, height], 1)
            which = np.zeros(n, int)
            poplars = {"Lombardy_Poplar": 1.0}
            self.plant(f"Poplars{name}", poplars, (s, lateral), size, 0.15, POPLARS, which=which, tilts=tilts)

    def soundwall(self):
        """A hedge in front of the sound walls, weeds, and the tops of garden trees behind the walls."""
        rng, wall = self.rng, self.road.section.wall
        along = np.arange(self.start, min(self.end + 500.0, self.horizon), 1.9)
        for name, side in (("Right", -1.0), ("Left", 1.0)):
            s = along[np.sin(along / 47.0 + (0.5 if side > 0 else 2.2)) > -0.55]
            lateral = side * (wall - 1.25 + rng.normal(0, 0.18, len(s)))
            hedge = {"Oleander": 2.6, "Privet": 1.9, "Boxwood": 1.3}
            self.plant(f"Hedge{name}", hedge, (s, lateral), (0.75, 1.3), 0.08, LEAVES, [0.6, 0.25, 0.15])
        where = self.places(self.start - 100, self.horizon, wall + 4.0, wall + 150.0, 0.0085, 1.6)
        trees = {"Sycamore": 17.0, "Red_Maple": 13.0, "White_Ash": 14.0}
        n = len(where[0])
        which = rng.choice(4, n, p=[0.35, 0.25, 0.20, 0.20])  # the last kind is a smaller sycamore
        size = rng.uniform(0.75, 1.25, n)
        size = np.where(which == 3, 15.0 / 17.0 * size, size)
        self.plant("Trees", trees, where, size, 0.2, LEAVES, which=which % 3)
        where = self.places(self.start, self.end, self.edge + 0.6, wall - 1.6, 0.35)
        self.plant("Grass", dict.fromkeys(list(GRASSES)[:3], 1.0), where, (0.18, 0.45), 0.03, CITY_GRASS)

    def valley(self):
        """Rows of trees along the fields, scattered oaks and bushes."""
        rng = self.rng
        along = np.arange(self.start - 80, self.horizon, 9.5)
        for name, side in (("Right", -1.0), ("Left", 1.0)):
            # one random number for the whole row, so it shifts all its trees together
            s = along[np.sin(along / 211.0 + (0.3 if side > 0 else 1.9)) > -0.25] + rng.normal(0, 1.2)
            lateral = side * (self.edge + 31.0 + rng.normal(0, 1.5, len(s)))
            trees = {"Sycamore": 16.0, "Black_Oak": 12.0, "White_Ash": 14.0}
            self.plant(f"Row{name}", trees, (s, lateral), (0.75, 1.25), 0.2, LEAVES, [0.5, 0.3, 0.2])
        groves = self.groves(0.3, usual=0.3)
        where = self.places(self.start - 200, self.horizon, self.edge + 45.0, 800.0, 0.0011, 1.4, groves)
        oaks = dict.fromkeys(("Black_Oak", "Shumard_Oak", "White_Ash"), 1.0)
        self.plant("Oaks", oaks, where, (8.0, 15.0), 0.3, LEAVES)
        where = self.places(self.start, self.end + 300, self.edge + 14.0, self.edge + 30.0, 0.006)
        self.plant("Bushes", {"Oleander": 1.0, "Juniper": 1.0}, where, (1.2, 2.6), 0.05, BUSHES)

    # ---- helpers ----

    def groves(self, stretch: float, lowest: float = 0.0, usual: float = 0.35) -> Callable:
        """Make a function that tells how likely a plant is to grow somewhere, so that they stand in groups."""
        return lambda s, lateral: np.clip(usual + 0.9 * self.road.mounds(s * stretch, lateral * stretch), lowest, 1.0)

    def places(
        self,
        first: float,
        last: float,
        near: float,
        far: float,
        per_m2: float,
        crowding: float = 1.0,
        likely: Callable | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pick random places on both sides of the road. With crowding above 1, more of them are close to the road."""
        rng = self.rng
        n = int(per_m2 * (last - first) * (far - near) * 2)
        s = rng.uniform(first, last, n)
        side = rng.choice([-1.0, 1.0], n)
        lateral = side * (near + (far - near) * rng.random(n) ** crowding)
        keep = np.abs(lateral) < np.where(lateral > 0, self.road.usable_width(1), self.road.usable_width(-1))
        if likely:
            keep &= rng.random(n) < likely(s, lateral)
        return s[keep], lateral[keep]

    def plant(
        self,
        name: str,
        species: dict[str, float],
        where: tuple[np.ndarray, np.ndarray],
        size: tuple[float, float] | np.ndarray,
        sink: float,
        colours: tuple,
        shares: list[float] | None = None,
        which: np.ndarray | None = None,
        tilts: np.ndarray | None = None,
    ):
        """Put one plant on each place.

        species     name of the 3D models with their typical heights
        size        times the typical height: lowest and highest, or one value per plant
        sink        metres that the plants stand in the ground
        shares      how common each species is; all are equally common without it
        which       species of each plant, instead of a random one
        """
        rng, (s, lateral), n = self.rng, where, len(where[0])
        if not n:
            return
        if which is None:
            which = rng.choice(len(species), n, p=shares) if shares else rng.integers(0, len(species), n)
        if isinstance(size, tuple):
            size = rng.uniform(*size, n)
        typical = np.array(list(species.values()))[which]
        scales = size * (typical if size.ndim == 1 else typical[:, None])
        x, y, _, _ = self.road.pose(s, lateral)
        positions = np.stack([x, y, self.road.ground_height(s, lateral) - sink], 1)

        path = f"/World/Plants/{name}"
        UsdGeom.PointInstancer.Define(self.stage, path)
        low = name in ("Grass", "Bushes") or name.startswith("Hedge")
        folder = f"{NVIDIA_ASSETS}/Assets/Vegetation/{'Shrub' if low else 'Trees'}"
        models = reference_models(
            self.stage, path, [f"{folder}/{plant}.usd" for plant in species], [1.0] * len(species)
        )
        scatter(self.stage, path, models, which, positions, scales, rng.uniform(0, 2 * math.pi, n), tilts)
        self.colours[path] = colours

    def colour(self):
        """Give the plants their colours, once their models are loaded."""
        for path, leaves in self.colours.items():
            root = self.stage.GetPrimAtPath(path)
            for prim in list(Usd.PrimRange(root)):
                if prim.IsInstance():
                    prim.SetInstanceable(False)
            for prim in Usd.PrimRange(root):
                if prim.GetTypeName() == "Shader":
                    set_colours(UsdShade.Shader(prim), leaves)


def set_colours(shader: UsdShade.Shader, leaves: tuple):
    """Change the colours of one plant material."""
    name = shader_name(shader)
    is_bark = any(word in name for word in BARK_WORDS)
    brightness, desaturation, tint, _ = BARK if is_bark else leaves
    tone(shader, brightness, desaturation, tint)
    if leaves[3] is not None:
        shader.CreateInput("reflection_roughness_constant", FLOAT).Set(leaves[3])


def join(parts: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
    """Put several groups of places together."""
    return tuple(np.concatenate(values) for values in zip(*parts))
