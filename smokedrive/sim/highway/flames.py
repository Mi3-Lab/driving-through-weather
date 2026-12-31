"""The fire beside the road: flame pictures that flicker, their light, and burnt ground. Its smoke is in smoke/."""

import math

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

from smokedrive.scenes.highway import HighwayScene
from smokedrive.sim.highway.materials import Materials, image
from smokedrive.sim.usd import create_mesh

SETS = 4  # sets of flames that are shown in turn
PICTURES = 8  # flames next to each other in the image
WIND = np.array([0.95, 0.31, 0.0])
GLOW_COLOUR = (1.0, 0.42, 0.10)


class Flames:
    """All flames of a scene."""

    def __init__(self, stage: Usd.Stage, scene: HighwayScene, materials: Materials, rng: np.random.Generator):
        """Add the fire of a scene."""
        self.stage, self.scene, self.fire = stage, scene, scene.script.fire
        # A bright sky needs brighter flames.
        flame_brightness, self.glow = {"night": (900.0, 400.0), "overcast": (1800.0, 60000.0)}.get(
            scene.script.light, (6000.0, 9000.0)
        )
        self._add_burnt_ground(materials)
        self.flames = self._add_flames(materials, flame_brightness, rng)
        self.lights = [self._add_light(k, point) for k, point in enumerate(scene.flames())]

    def flicker(self, frame: int):
        """Show the next set of flames and change the light a little."""
        for k, flames in enumerate(self.flames):
            (flames.MakeVisible if k == frame % SETS else flames.MakeInvisible)()
        for k, light in enumerate(self.lights):
            wave = 0.8 + 0.25 * math.sin(1.7 * frame + 2.1 * k) + 0.15 * math.sin(4.3 * frame + k)
            light.GetIntensityAttr().Set(self.glow * wave)

    def _front(self, share: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Get the front of the fire as distances along and beside the road, for shares of its length."""
        fire, script = self.fire, self.scene.script
        waves = max(3, int(fire.length / 25.0))
        s = self.scene.ego_start + fire.ahead + fire.length * share
        beside = fire.distance + 14.0 * np.sin(1.3 * (share * waves - 0.5) + script.number)
        return s, self.scene.road.paved_edge + beside

    def _add_flames(self, materials: Materials, brightness: float, rng: np.random.Generator) -> list:
        """Add the flames: each one is a picture on two crossed panels."""
        road, fire = self.scene.road, self.fire
        grass_fire = road.landscape_name == "valley"  # lower than burning brush
        material = materials.make(
            "Flame",
            diffuse_color_constant=(0.0, 0.0, 0.0),
            enable_emission=True,
            emissive_color_texture=image("fire_flames.png"),
            emissive_color=(1.0, 1.0, 1.0),
            emissive_intensity=brightness,
            enable_opacity=True,
            enable_opacity_texture=True,
            opacity_texture=image("fire_alpha.png"),
            opacity_threshold=0.35,
            reflection_roughness_constant=1.0,
            specular_level=0.0,
        )
        n = int(fire.length / (0.42 if grass_fire else 0.6))
        s, beside = self._front(rng.random(n))
        spot_fires = np.where(rng.random(n) < 0.12, rng.uniform(3.0, 22.0, n), 0.0)
        lateral = fire.side * (beside + rng.normal(0, 2.0, n) + spot_fires)
        x, y, _, _ = road.pose(s, lateral)
        foot = np.stack([x, y, road.ground_height(s, lateral) - 0.15], 1)
        usual, highest = (1.6, 4.0) if grass_fire else (3.0, 9.0)
        usual_height = np.clip(rng.lognormal(0.0, 0.45, n) * usual, 0.5, highest)
        width = usual_height * rng.uniform(0.6, 1.0, n)
        yaw = rng.uniform(0, np.pi, n)

        sets = []
        for k in range(SETS):
            height = usual_height * rng.uniform(0.7, 1.3, n)
            picture = rng.integers(0, PICTURES, n)
            top = height[:, None] * (np.array([0.0, 0.0, 1.0]) + rng.normal(0.12, 0.08, n)[:, None] * WIND)
            corners = []
            for angle in (yaw, yaw + np.pi / 2):
                half = np.stack([np.cos(angle), np.sin(angle), np.zeros(n)], 1) * width[:, None] / 2
                corners.append(np.stack([foot - half, foot + half, foot + half + top, foot - half + top], 1))
            left, right = picture / PICTURES + 0.004, (picture + 1) / PICTURES - 0.004
            zero, one = np.zeros(n), np.ones(n)
            st = np.stack([left, zero, right, zero, right, one, left, one], 1).reshape(-1, 2)
            points = np.concatenate(corners).reshape(-1, 3)
            faces = np.arange(len(points)).reshape(-1, 4)
            path = f"/World/Fire/Flames{k}"
            mesh = create_mesh(self.stage, path, points, faces, material, st=np.tile(st, (2, 1)))
            _cast_no_shadow(mesh)
            sets.append(mesh)
        return sets

    def _add_burnt_ground(self, materials: Materials):
        """Add black patches from the front of the fire to about 30 m behind it."""
        road, rng = self.scene.road, np.random.default_rng(7600 + self.scene.script.number)
        n = int(self.fire.length * 2.2)
        s, beside = self._front(rng.random(n))
        lateral = self.fire.side * (beside + rng.uniform(-1.0, 30.0, n))
        radius, turn = rng.uniform(1.2, 3.6, n), rng.uniform(0, 2 * np.pi, n)

        def at(s: np.ndarray, lateral: np.ndarray, up: float) -> np.ndarray:
            """Get points just above the ground."""
            x, y, _, _ = road.pose(s, lateral)
            return np.stack([x, y, road.ground_height(s, lateral) + up], 1)

        points = [at(s, lateral, 0.07)]  # the middle, then eight corners
        for k in range(8):
            r, angle = radius * rng.uniform(0.6, 1.15, n), turn + k * np.pi / 4
            points.append(at(s + r * np.cos(angle), lateral + r * np.sin(angle), 0.06))
        middle = 9 * np.arange(n)
        faces = np.concatenate([np.stack([middle, middle + 1 + k, middle + 1 + (k + 1) % 8], 1) for k in range(8)])
        black = materials.plain("Burnt", (0.012, 0.011, 0.010), 1.0, specular_level=0.0)
        mesh = create_mesh(self.stage, "/World/Fire/Burnt", np.stack(points, 1).reshape(-1, 3), faces, black)
        _cast_no_shadow(mesh)

    def _add_light(self, k: int, point: tuple[float, float, float]) -> UsdLux.SphereLight:
        """Add the light of a part of the fire."""
        light = UsdLux.SphereLight.Define(self.stage, f"/World/Fire/Glow{k}")
        light.CreateRadiusAttr(1.6)
        light.CreateColorAttr(Gf.Vec3f(*GLOW_COLOUR))
        light.CreateIntensityAttr(self.glow)
        x, y, z = point
        UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(x, y, z + 0.8))
        # Otherwise the camera sees a white ball.
        light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
        return light


def _cast_no_shadow(mesh: UsdGeom.Mesh):
    """Keep an object from casting a shadow."""
    mesh.GetPrim().CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
