"""The desert interstate."""

import math

import numpy as np

from smokedrive.scenes.open_country_road import fbm
from smokedrive.sim.open_country.planting import plant, plant_shaders, scatter_points
from smokedrive.sim.open_country.shapes import add_dashes, add_model_part, add_ribbon
from smokedrive.sim.open_country.world import OpenWorld
from smokedrive.sim.usd import create_mesh, grid_faces, scatter, tone

FENCE = 48.0  # offset of the fence on both sides
# columns of the ground near the road, without the two carriageways
GROUND = np.array(
    [-150, -120, -95, -75, -60, -50, -42, -36, -31, -28, -25, -23, -21.5, -20.6, -9.1, -8.2, -6, -4, -2, 0]
    + [2, 4, 6, 8.2, 9.1, 20.6, 21.5, 23, 25, 28, 31, 36, 42, 50, 60, 75, 95, 120, 150],
    float,
)


class World(OpenWorld):
    """The desert interstate, ready to render."""

    def add_road(self):
        """Add both carriageways with their paint, markers and gravel shoulders."""
        road, stage, paint = self.road, self.stage, self.materials
        s = np.arange(road.s[0], road.s[-1] + 0.1, 2.0)
        asphalt = self.add_asphalt_material("asphalt_dust" if self.scene.condition == "dust" else "asphalt")
        width = road.paved - road.median
        for side, tag in ((1, "L"), (-1, "R")):
            columns = (np.linspace(road.median, road.paved, 5) * side)[::side]
            across = (np.abs(columns) - road.median) / width
            add_ribbon(stage, f"/World/Road/Asphalt{tag}", asphalt, road, s, columns, across=across)
            yellow = np.sort(side * np.array([road.yellow, road.yellow + 0.15]))
            add_ribbon(stage, f"/World/Road/Yellow{tag}", paint["paint_yellow"], road, s, yellow, 0.015, along=2.0)
            edge = np.sort(side * np.array(road.edge))
            add_ribbon(stage, f"/World/Road/Edge{tag}", paint["paint_white"], road, s, edge, 0.015, along=2.0)
            add_dashes(
                stage, f"/World/Road/Dash{tag}", paint["paint_white"], road, side * road.divider, road.s[0], road.s[-1]
            )
            gravel = np.sort(side * np.array([road.paved - 0.05, road.gravel + 0.6]))
            add_ribbon(stage, f"/World/Road/Gravel{tag}", paint["gravel"], road, s, gravel, -0.02, tile=6.0)
        # reflective markers on our lane line, white, and on the yellow line, yellow
        for k, at in enumerate(np.arange(math.ceil(self.first / 24.0) * 24.0 + 7.5, self.last + 500.0, 24.0)):
            self.reflectors.add_marker(
                f"white{k}", at, -road.divider, 0.012, (0.11, 0.035), (1.0, 1.0, 0.95), 9.0, tilt=0.9
            )
            self.reflectors.add_marker(
                f"yellow{k}", at + 12.0, -(road.yellow + 0.075), 0.012, (0.11, 0.035), (1.0, 0.72, 0.1), 7.0, tilt=0.9
            )
        end = self.last + 400.0
        self.reflectors.add_markers_on_posts(
            "RightPosts", self.first, end, -(road.gravel + 0.5), 80.0, (1.0, 1.0, 0.95)
        )
        self.reflectors.add_markers_on_posts(
            "MedianPosts", self.first + 40.0, end, -(road.median - 0.8), 160.0, (1.0, 0.75, 0.1)
        )

    def add_ground(self):
        """Add the desert floor, the far plain and the mountain ranges on the horizon."""
        road = self.road
        s = np.arange(road.s[0], road.s[-1] + 0.1, 4.0)
        add_ribbon(
            self.stage,
            "/World/Ground/Near",
            self.materials["ground"],
            road,
            s,
            GROUND,
            -0.04,
            on_ground=True,
            tile=40.0,
            bumps=7.0,
        )
        self.add_far_ground(7200.0, 120.0)
        self._add_mountains()

    def _add_mountains(self):
        """Add ranges 7 to 36 km away."""
        centre = self.road.xy[len(self.road.xy) // 2]
        angles = np.linspace(0, 2 * np.pi, 241)
        radii = np.array([7000.0, 8500, 10500, 13000, 16500, 21000, 27000, 36000])
        angle, radius = np.meshgrid(angles, radii)
        X, Y = centre[0] + radius * np.cos(angle), centre[1] + radius * np.sin(angle)
        ridge = 1 - np.abs(fbm(X / 9000.0, Y / 9000.0, 5, 77) - 0.5) * 2
        where = np.clip((fbm(X / 30000.0 + 3.1, Y / 30000.0, 2, 78) - 0.42) * 6, 0, 1)
        base = float(np.interp(1800.0, self.road.s, self.road.z)) - 40.0
        Z = base + 1500.0 * ridge**2.2 * where * np.clip((radius - 7000.0) / 5000.0, 0, 1)
        points = np.stack([X, Y, Z], -1).reshape(-1, 3)
        width = len(angles)
        faces = grid_faces(len(radii), width)[:, [0, 3, 2, 1]]  # the corners in the other order
        create_mesh(
            self.stage, "/World/Ground/Mountains", points, faces, self.materials["mountain"], points[:, :2] / 900.0
        )

    def add_surroundings(self):
        """Add dry shrubs, grass, rocks, agaves and the fence."""
        road, rng = self.road, np.random.default_rng(1207)
        start, end = self.first - 60.0, self.last + 500.0
        length = end - start

        def spread(name, models, heights, per_metre, strips, sizes, seed, power=1.0):
            """Scatter one kind of plant or rock."""
            x, y = scatter_points(road, rng, int(length * per_metre), start, end, strips, power)
            plant(self.stage, road, name, models, heights, x, y, rng.uniform(*sizes, len(x)), seed)

        shrubs = [f"Shrub/{name}.usd" for name in ("Holly", "Barberry", "Boxwood")]
        spread("Scrub", shrubs, [0.9, 0.8, 0.7], 3.2, [(24.0, 150.0, 0), (1.5, 8.0, 0)], (0.5, 1.5), 11, 1.3)
        grass = [f"Shrub/{name}.usd" for name in ("Prairie_Dropseed", "Fountain_Grass_Short", "Grass_Short_A")]
        spread("Grass", grass, [0.45, 0.5, 0.3], 3.5, [(22.5, 90.0, 0), (0.5, 8.6, 0)], (0.6, 1.5), 12, 1.6)
        rocks = [f"Rocks/rock_small_{k:02d}.usda" for k in (1, 3, 5, 7, 9, 11)]
        spread("Rocks", rocks, [0.3] * 6, 0.9, [(22.5, 120.0, 0), (0.5, 8.5, 0)], (0.4, 2.2), 13)
        spread("Agave", ["Plant_Tropical/Agave.usd"], [1.0], 0.05, [(30.0, 140.0, 0)], (0.7, 1.4), 14)
        self._add_fence(start, end)

    def _add_fence(self, start: float, end: float):
        """Add the posts of the fence that marks the edge of the highway land."""
        root = "/World/Props/Fence"
        post = add_model_part(self.stage, f"{root}/Proto", self.materials["steel"], (0.07, 0.07, 1.35), (0, 0, 0.6))
        s = np.arange(start, end, 4.0)
        positions = []
        for side in (1, -1):
            x, y, _, _ = self.road.pose(s, side * FENCE)
            positions.append(np.stack([x, y, self.road.ground_z(x, y)], 1))
        positions = np.concatenate(positions)
        n = len(positions)
        scatter(self.stage, root, [post], np.zeros(n), positions, np.ones(n), np.zeros(n))

    def tone_plants(self):
        """Turn the shrubs grey-olive and dusty, and the grass into dry bunch grass."""
        night = self.air.night
        for path, shader in plant_shaders(self.stage):
            if "/Scrub" in path or "/Agave" in path:
                tone(shader, 0.5 if night else 0.95, 0.68, (0.80, 0.84, 0.70))
            elif "/Grass" in path:
                tone(shader, 0.36 if night else 0.8, 0.55, (0.90, 0.80, 0.58))
