"""Guardrails, posts, signs, utility poles and plants beside the country road."""

import numpy as np
from pxr import Usd, UsdShade

from smokedrive.scenes.country_road import RAIL_END, RAIL_GAP, RAIL_START, CountryRoad
from smokedrive.sim.city.models import Model
from smokedrive.sim.city.street_side import TREE, cut_out_leaves
from smokedrive.sim.country.surface import CountryMaterials
from smokedrive.sim.highway.furniture import add_guardrail
from smokedrive.sim.highway.plants import GRASSES, OAKS
from smokedrive.sim.usd import NVIDIA_ASSETS, add_boxes, reference_models, scatter


def add_roadside(stage: Usd.Stage, road: CountryRoad, materials: CountryMaterials, signs: tuple[float, float]):
    """Add guardrails, posts, warning signs at two places, and utility poles."""
    spans = [(RAIL_START, RAIL_END)]
    if road.bridge:
        spans = [(RAIL_START, road.bridge[0] - RAIL_GAP), (road.bridge[1] + RAIL_GAP, RAIL_END)]
    for k, span in enumerate(spans):
        for side in (-1, 1):
            add_guardrail(stage, f"Rail{k}_{side + 1}", road, *span, side, materials)

    def add(
        name: str, s: np.ndarray, lateral: float, up: float, size: tuple, material: UsdShade.Material, on_land=False
    ):
        """Add a row of boxes. Their height is measured from the road, or from the land."""
        x, y, z, heading = road.pose(s, lateral)
        z = road.ground_height(s, lateral) if on_land else z
        add_boxes(stage, f"/World/Roadside/{name}", material, np.stack([x, y, z + up], 1), size, heading)

    posts = np.arange(RAIL_START, RAIL_END + 0.1, 20.0)
    if road.bridge:
        posts = posts[(posts < road.bridge[0] - 10.0) | (posts > road.bridge[1] + 10.0)]
    poles = np.arange(-60.0, RAIL_END + 0.1, 56.0)
    for side in (-1, 1):
        add(f"Posts{side + 1}", posts, side * 5.3, 0.55, (0.13, 0.13, 1.10), materials.white)
        add(f"Reflectors{side + 1}", posts, side * 5.3, 0.93, (0.15, 0.16, 0.12), materials.yellow)
        add(f"Poles{side + 1}", poles, side * 9.0, 4.0, (0.22, 0.22, 8.0), materials.wood, on_land=True)
        add(f"Crossarms{side + 1}", poles, side * 9.0, 7.4, (0.20, 2.0, 0.15), materials.wood, on_land=True)
    s = np.array(signs)
    add("SignPoles", s, -5.4, 1.1, (0.12, 0.12, 2.2), materials.metal)
    add("Signs", s, -5.4, 2.15, (0.08, 1.15, 1.15), materials.orange)
    add("ExclamationMarks", s - 0.051, -5.4, 2.24, (0.025, 0.10, 0.48), materials.dark)
    add("ExclamationDots", s - 0.051, -5.4, 1.91, (0.025, 0.10, 0.10), materials.dark)


class Planter:
    """Plants everything along the road."""

    def __init__(self, stage: Usd.Stage, road: CountryRoad, dry: bool, rng: np.random.Generator):
        """Plant dry scrub, or grass, bushes and scattered oaks."""
        self.stage, self.road, self.rng = stage, road, rng
        horizon = road.end - 20.0
        where = self.places(-60.0, 520.0, 5.4, 42.0, 0.20 if dry else 0.55, 1.25, patchy=0.35)
        self.plant("Grass", "Shrub", GRASSES, where, (0.7, 1.5), 0.03, [0.26, 0.26, 0.2, 0.1, 0.18])
        if dry:
            where = self.places(-250.0, horizon, 9.0, 560.0, 0.0105, 1.25)
            bushes = {"Juniper": 0.9, "Barberry": 0.75, "Boxwood": 0.6}
            self.plant("Bushes", "Shrub", bushes, where, (0.6, 1.7), 0.06, [0.5, 0.3, 0.2])
        else:
            where = self.places(-250.0, horizon, 26.0, 700.0, 0.0026, 1.35)
            self.plant("Oaks", "Trees", OAKS, where, (6.5, 13.0), 0.35, [0.42, 0.28, 0.12, 0.18])
            where = self.places(-150.0, horizon, 9.0, 420.0, 0.0062, 1.3)
            bushes = {"Juniper": 1.3, "Barberry": 1.1, "Privet": 1.8}
            self.plant("Bushes", "Shrub", bushes, where, (0.6, 1.6), 0.05)
        self.shrubs(dry)
        if not dry:
            self.trees()

    def places(
        self, first: float, last: float, near: float, far: float, density: float, crowding: float, patchy: float = 0.45
    ) -> tuple[np.ndarray, np.ndarray]:
        """Choose random places on both sides, more of them near the road and in patches."""
        rng, road = self.rng, self.road
        n = int(density * (last - first) * (far - near) * 2)
        s = rng.uniform(first, last, n)
        lateral = rng.choice([-1.0, 1.0], n) * (near + (far - near) * rng.random(n) ** crowding)
        away = np.abs(lateral)
        patches = np.sin(0.021 * s + 1.3 * road.number) * np.sin(0.033 * away + 0.7 * road.number)
        patches = patches + 0.5 * np.sin(0.0047 * s - 0.006 * lateral)
        keep = rng.random(n) < np.clip(0.45 + patchy * patches, 0.05, 1.0)
        if road.bend:
            keep &= lateral < road.bend - 15.0
        if road.bridge:  # nothing grows in the stream
            keep &= (np.abs(s - np.mean(road.bridge)) >= 30.0) | (away >= 14.0)
        return s[keep], lateral[keep]

    def plant(
        self,
        name: str,
        folder: str,
        kinds: dict[str, float],
        where: tuple[np.ndarray, np.ndarray],
        sizes: tuple[float, float],
        sink: float,
        shares: list[float] | None = None,
    ):
        """Plant a mixture of NVIDIA's plants. `kinds` gives the height of each at size 1."""
        rng, n = self.rng, len(where[0])
        which = rng.choice(len(kinds), n, p=shares) if shares else rng.integers(0, len(kinds), n)
        size = rng.uniform(*sizes, n) * np.array(list(kinds.values()))[which]
        yaws, root = rng.uniform(0, 2 * np.pi, n), f"/World/Plants/{name}"
        urls = [f"{NVIDIA_ASSETS}/Assets/Vegetation/{folder}/{kind}.usd" for kind in kinds]
        models = reference_models(self.stage, root, urls, [1.0] * len(kinds))
        scatter(self.stage, root, models, which, self.on_land(*where) - [0.0, 0.0, sink], size, yaws)

    def shrubs(self, dry: bool):
        """Plant one kind of shrub at regular distances."""
        s = np.arange(-88.0, RAIL_END + 1.0, 36.0 if dry else 22.0)
        k, rows = np.arange(len(s)), np.array([12.0, 16.0, 22.0, 30.0])
        smallest, more = (0.55, 0.55) if dry else (0.8, 1.0)
        for side in (-1, 1):
            lateral = side * rows[(7 * k + side + self.road.number) % 4]
            heights = smallest + more * (0.5 + 0.5 * np.sin(2.7 * k + side))
            self.plant_one_kind("shrub_02", side, s, lateral, heights, 137.0 * k + 19.0 * self.road.number)

    def trees(self):
        """Plant tall trees at regular distances."""
        s = np.arange(-76.0, RAIL_END + 1.0, 44.0)
        k = np.arange(len(s))
        for side in (-1, 1):
            heights = 6.5 + 4.0 * (0.5 + 0.5 * np.sin(2.1 * k + side))
            lateral = side * np.where(k % 2, 22.0, 30.0)
            self.plant_one_kind(TREE, side, s, lateral, heights, 113.0 * k + 37.0 * side)

    def plant_one_kind(
        self, name: str, side: int, s: np.ndarray, lateral: np.ndarray, heights: np.ndarray, yaws: np.ndarray
    ):
        """Plant one of the models in assets/city."""
        model, root = Model(name), f"/World/Plants/{name}{side + 1}"
        path = model.load_at_origin(self.stage, f"{root}/Plant")
        if name == TREE:
            cut_out_leaves(self.stage, model, path)
        low, high = model.size()
        scales = heights / (high[2] - low[2])
        scatter(self.stage, root, [path], np.zeros(len(s)), self.on_land(s, lateral), scales, np.radians(yaws))

    def on_land(self, s: np.ndarray, lateral: np.ndarray) -> np.ndarray:
        """Get world points on the land."""
        x, y, _, _ = self.road.pose(s, lateral)
        return np.stack([x, y, self.road.ground_height(s, lateral)], 1)
