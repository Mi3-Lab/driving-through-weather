"""The farm road."""

import math

import numpy as np
from pxr import Gf, UsdGeom, UsdShade, Vt

from smokedrive.sim.open_country.planting import plant, plant_shaders, scatter_points
from smokedrive.sim.open_country.shapes import add_dashes, add_model_part, add_post, add_prism, add_ribbon
from smokedrive.sim.open_country.world import OpenWorld
from smokedrive.sim.usd import add_cylinder, create_mesh, scatter, tone

# The power poles are 1.4 m lower than a pole with a 10.8 m shaft. This is added to the heights of all their parts.
POLE_DROP = -1.4
# columns of the ground on the right of the road; the left has the same, mirrored
GROUND = np.array([-150, -120, -95, -75, -60, -48, -38, -30, -24, -19, -15, -12.5, -11, -9.4, -8.2, -7, -5.5, 0], float)
FIELD = 12.5  # beyond this offset on the left are the rows of a field


class World(OpenWorld):
    """The farm road, ready to render."""

    def add_road(self):
        """Add pavement, paint, markers, gravel shoulders and the walls of the bridge."""
        road, stage, paint = self.road, self.stage, self.materials
        s = np.arange(road.s[0], road.s[-1] + 0.1, 2.0)
        asphalt = self.add_asphalt_material("asphalt")
        add_ribbon(stage, "/World/Road/Asphalt", asphalt, road, s, np.linspace(-road.paved, road.paved, 7))
        for tag, columns in (("L", np.array(road.edge)), ("R", -np.array(road.edge)[::-1])):
            add_ribbon(stage, f"/World/Road/Edge{tag}", paint["paint_white"], road, s, columns, 0.015, along=2.0)
        yellow = paint["paint_yellow"]
        add_ribbon(stage, "/World/Road/YellowR", yellow, road, s, np.array([-0.17, -0.07]), 0.015, along=2.0)
        add_dashes(stage, "/World/Road/YellowLdash", yellow, road, 0.12, road.s[0], 1250.0, half=0.05)
        solid = s[s >= 1250.0]  # no passing from here on
        add_ribbon(stage, "/World/Road/YellowL", yellow, road, solid, np.array([0.07, 0.17]), 0.015, along=2.0)
        for side, tag in ((1, "L"), (-1, "R")):
            gravel = np.sort(side * np.array([road.paved - 0.05, road.gravel + 0.3]))
            add_ribbon(stage, f"/World/Road/Gravel{tag}", paint["gravel"], road, s, gravel, -0.02, tile=6.0)
        for k, at in enumerate(np.arange(math.ceil(self.first / 14.6) * 14.6, self.last + 400.0, 14.6)):
            self.reflectors.add_marker(f"yellow{k}", at, 0.0, 0.012, (0.11, 0.035), (1.0, 0.72, 0.1), 8.0, tilt=0.9)
        for side, tag in ((1, "L"), (-1, "R")):
            self._add_parapet(side, tag)
        self.reflectors.add_markers_on_posts("RightPosts", 1300.0, 1800.0, -(road.gravel + 0.4), 30.0, (1.0, 1.0, 0.95))

    def _add_parapet(self, side: int, tag: str):
        """Add one wall of the bridge over the canal, with a marker at both ends."""
        road, concrete = self.road, self.materials["concrete"]
        s = np.arange(road.canal - road.parapet_length, road.canal + road.parapet_length + 0.1, 2.0)
        inner, outer = side * (road.parapet - 0.15), side * (road.parapet + 0.15)
        name = f"/World/Road/Parapet{tag}"
        columns = np.array(sorted((inner, outer)))
        add_ribbon(self.stage, f"{name}_top", concrete, road, s, columns, 0.82, tile=2.5)
        n = len(s)
        faces = [(i, i + 1, i + 1 + n, i + n) for i in range(n - 1)]
        st = np.concatenate([np.stack([s / 2.5, np.full(n, h)], 1) for h in (0.0, 0.6)])
        for face, lateral in (("in", inner), ("out", outer)):
            x, y, z, _ = road.pose(s, lateral)
            points = np.concatenate([np.stack([x, y, z - 0.6], 1), np.stack([x, y, z + 0.82], 1)])
            create_mesh(self.stage, f"{name}_{face}", points, faces, concrete, st)
        ends = (road.canal - 17.0, road.canal + 17.0)
        for k, (at, facing) in enumerate(zip(ends, (1, -1))):
            self.reflectors.add_marker(
                f"bridge{tag}{k}",
                at,
                side * road.parapet,
                0.45,
                (0.15, 0.45),
                (1.0, 0.75, 0.1),
                30.0,
                facing=facing,
            )

    def add_ground(self):
        """Add the verges, the field, the water in the canal and the plain out to the horizon."""
        road, ground = self.road, self.materials["ground"]
        s = np.arange(road.s[0], road.s[-1] + 0.1, 4.0)
        near = {"lift": -0.04, "on_ground": True, "bumps": 7.0}
        add_ribbon(self.stage, "/World/Ground/Right", ground, road, s, GROUND, tile=40.0, **near)
        left = -GROUND[::-1]
        add_ribbon(self.stage, "/World/Ground/LeftVerge", ground, road, s, left[left <= FIELD], tile=40.0, **near)
        field = left[left >= FIELD]
        rows = self.materials["furrows"]
        add_ribbon(
            self.stage, "/World/Ground/LeftField", rows, road, s, field, along=12.16, across=field / 12.16, **near
        )
        self._add_water()
        self.add_far_ground(4200.0, 100.0)

    def _add_water(self):
        """Add the water of the canal."""
        x, y, z, heading = (float(v) for v in self.road.centre_line(self.road.canal))
        along = np.array([math.cos(heading), math.sin(heading)])
        across = np.array([-math.sin(heading), math.cos(heading)])
        corners = [
            (*(np.array([x, y]) + a * along * 4.0 + b * across * 600.0), z - 2.35)
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
        normals = np.tile([0, 0, 1.0], (4, 1))
        water = self.materials["water"]
        create_mesh(self.stage, "/World/Ground/CanalWater", corners, [(0, 1, 2, 3)], water, normals=normals)

    def add_surroundings(self):
        """Add the orchard, the trees behind the field, grass, power poles and a farm."""
        road, rng = self.road, np.random.default_rng(1207)
        start, end = self.first - 60.0, self.last + 500.0

        # the orchard on the right: rows along the road, 6.7 m apart, with some trees missing
        along = np.arange(max(start, 60.0), end, 5.5)
        rows = -np.arange(13.5, 150.0, 6.7)
        S, L = np.meshgrid(along, rows)
        S = S.ravel() + rng.normal(0, 0.25, S.size)
        L = L.ravel() + rng.normal(0, 0.2, L.size)
        yard = (S > 760) & (S < 840) & (L > -75)
        keep = (rng.random(S.size) > 0.04) & (np.abs(S - road.canal) > 14.0) & ~yard
        x, y, _, _ = road.pose(S[keep], L[keep])
        orchard = ["Trees/Common_Apple.usd", "Trees/Dogwood.usd"]
        sizes = rng.uniform(0.85, 1.15, keep.sum())
        plant(self.stage, road, "Orchard", orchard, [5.6, 5.2], x, y, sizes, 21)

        oaks = ["Trees/Black_Oak.usd", "Trees/Honey_Locust.usd"]
        along = np.arange(start, end, 8.0)
        x, y, _, _ = road.pose(along, 110.0 + rng.normal(0, 2.0, len(along)))
        plant(self.stage, road, "Windbreak", oaks, [14.0, 12.0], x, y, rng.uniform(0.8, 1.2, len(along)), 22)
        x, y = scatter_points(road, rng, 14, start, end, [(9.5, 12.0, 1), (60.0, 140.0, 1)])
        plant(self.stage, road, "Oaks", oaks, [13.0, 11.0], x, y, rng.uniform(0.8, 1.25, len(x)), 23)

        names = ("Prairie_Dropseed", "Switchgrass", "Grass_Short_A", "Grass_Short_B", "Fountain_Grass_Short")
        x, y = scatter_points(road, rng, int((end - start) * 9), start, end, [(5.7, 12.0, 0)], 1.4)
        grass = [f"Shrub/{name}.usd" for name in names]
        heights = [0.5, 0.8, 0.3, 0.3, 0.55]
        plant(self.stage, road, "Grass", grass, heights, x, y, rng.uniform(0.6, 1.5, len(x)), 24)

        self._add_power_line(start, end)
        self._add_farm()

    def _add_power_line(self, start: float, end: float):
        """Add wooden poles every 46 m on the left, with three sagging wires."""
        road, wood = self.road, self.materials["wood"]
        s = np.arange(math.floor(start / 46.0) * 46.0, end, 46.0)
        root = "/World/Props/Poles"
        UsdGeom.Xform.Define(self.stage, f"{root}/Proto")
        shaft = (0.28, 0.28, 10.8 + POLE_DROP)
        offset = (0, 0, 5.2 + POLE_DROP / 2)
        add_model_part(self.stage, f"{root}/Proto/shaft", wood, shaft, offset, round_=True)
        add_model_part(self.stage, f"{root}/Proto/arm", wood, (0.11, 2.4, 0.13), (0, 0, 9.9 + POLE_DROP))
        x, y, _, heading = road.pose(s, road.pole_line)
        ground = road.ground_z(x, y)
        n = len(s)
        scatter(self.stage, root, [f"{root}/Proto"], np.zeros(n), np.stack([x, y, ground], 1), np.ones(n), heading)
        u = np.linspace(0, 1, 9)
        sag = 0.9 * 4 * u * (1 - u)
        spans = []
        for aside in (-1.05, 0.0, 1.05):
            wx, wy, _, _ = road.pose(s, road.pole_line + aside)
            for k in range(n - 1):
                z = ground[k] + (ground[k + 1] - ground[k]) * u + 10.05 + POLE_DROP - sag
                spans.append(np.stack([wx[k] + (wx[k + 1] - wx[k]) * u, wy[k] + (wy[k + 1] - wy[k]) * u, z], 1))
        wires = UsdGeom.BasisCurves.Define(self.stage, "/World/Props/Wires")
        wires.CreateTypeAttr("linear")
        wires.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.concatenate(spans).astype(np.float32)))
        wires.CreateCurveVertexCountsAttr([len(u)] * len(spans))
        wires.CreateWidthsAttr([0.03])
        wires.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        UsdShade.MaterialBindingAPI.Apply(wires.GetPrim()).Bind(self.materials["black"])

    def _add_farm(self):
        """Add barn, shed, house, water tank, yard lamp and two reflectors at the driveway."""
        road, red, stage = self.road, self.materials["metal_red"], self.stage

        def footprint(s: float, lateral: float, length: float, width: float) -> list:
            """Get the four corners of a building, a little under the road."""
            z = float(road.centre_line(s)[2]) - 0.3
            return [
                (*(float(v) for v in road.pose(s + a * length / 2, lateral + b * width / 2)[:2]), z)
                for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ]

        add_prism(stage, "/World/Farm/barn", self.materials["metal_grey"], footprint(800.0, -48.0, 24.0, 14.0), 6.3)
        add_prism(stage, "/World/Farm/shed", red, footprint(772.0, -40.0, 9.0, 7.0), 3.4)
        add_prism(stage, "/World/Farm/house", self.materials["stucco"], footprint(828.0, -30.0, 13.0, 9.0), 3.6)
        add_prism(stage, "/World/Farm/roof", red, footprint(828.0, -30.0, 14.0, 10.0), 0.25)
        UsdGeom.Xformable(stage.GetPrimAtPath("/World/Farm/roof")).AddTranslateOp().Set(Gf.Vec3d(0, 0, 3.6))
        x, y, z, _ = (float(v) for v in road.pose(786.0, -62.0))
        add_cylinder(stage, "/World/Farm/tank", 2.3, 5.0, red, (x, y, z + 2.2))
        x, y, z, _ = (float(v) for v in road.pose(812.0, -22.0))
        add_post(stage, "/World/Farm/lamp_post", self.materials["wood"], x, y, (z - 0.3, z + 7.0), 0.06)
        self.yard_lamp = (x, y, z + 6.9)
        for k, at in enumerate((806.0, 818.0)):
            self.reflectors.add_marker(
                f"drive{k}", at, -(road.gravel + 0.8), 0.75, (0.08, 0.08), (1.0, 0.1, 0.05), 20.0
            )

    def tone_plants(self):
        """Mute the neon blossoms of the orchard and darken the grass."""
        night = self.air.night
        for path, shader in plant_shaders(self.stage):
            if "/Orchard" in path:
                tone(shader, 0.6 if night else 0.85, 0.55)
            elif "/Grass" in path:
                tone(shader, 0.26 if night else 0.7, 0.25)
