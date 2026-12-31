"""The cones of the work zone and the rocks on the road."""

import math

import numpy as np
from pxr import Gf, Usd, UsdGeom

from smokedrive.scenes.actors import Obstacle
from smokedrive.scenes.country_road import CountryRoad
from smokedrive.sim.country.surface import CountryMaterials
from smokedrive.sim.usd import add_box, bind, create_mesh, grid_faces

CONE_HEIGHT = 0.8
BAND = 0.38, 0.54  # the white band around a cone, from and to this height


def add_obstacles(
    stage: Usd.Stage,
    road: CountryRoad,
    obstacles: tuple[Obstacle, ...],
    materials: CountryMaterials,
    rng: np.random.Generator,
):
    """Add everything that lies or stands on the road. The railings are part of the bridge."""
    for k, thing in enumerate(obstacles):
        ground = float(road.surface_z(thing.x, thing.y))
        if thing.kind == "cone":
            _add_cone(stage, thing, ground, materials, rng)
        elif thing.kind == "rock":
            _add_rock(stage, road, thing, k, ground, materials, rng)


def _add_cone(stage: Usd.Stage, cone: Obstacle, ground: float, materials: CountryMaterials, rng: np.random.Generator):
    """Add a traffic cone with a white band and a rubber foot."""
    path, radius = f"/World/Obstacles/{cone.name}", cone.width / 2
    body = UsdGeom.Cone.Define(stage, f"{path}/Body")
    body.CreateRadiusAttr(radius)
    body.CreateHeightAttr(CONE_HEIGHT)
    body.AddTranslateOp().Set(Gf.Vec3d(cone.x, cone.y, ground + CONE_HEIGHT / 2))
    bind(stage, f"{path}/Body", materials.cone)
    around = np.linspace(0.0, 2 * np.pi, 17)
    rings = []
    for up in BAND:
        reach = radius * (1.0 - up / CONE_HEIGHT) + 0.004
        x, y = cone.x + reach * np.cos(around), cone.y + reach * np.sin(around)
        rings.append(np.stack([x, y, np.full_like(x, ground + up)], 1))
    create_mesh(stage, f"{path}/Band", np.concatenate(rings), grid_faces(2, 17), materials.white)
    foot = cone.x, cone.y, ground + 0.018
    add_box(stage, f"{path}/Foot", (0.38, 0.38, 0.036), materials.dark, foot, math.radians(rng.uniform(0.0, 90.0)))


def _add_rock(
    stage: Usd.Stage,
    road: CountryRoad,
    rock: Obstacle,
    k: int,
    ground: float,
    materials: CountryMaterials,
    rng: np.random.Generator,
):
    """Add a bumpy rock with pieces that have broken off."""
    path, radius = f"/World/Obstacles/{rock.name}", rock.length / 2
    u, v = np.meshgrid(np.linspace(0.0, 2 * np.pi, 18), np.linspace(0.02, np.pi - 0.02, 12), indexing="ij")
    x, y, z = np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)
    bumps = 1.0 + 0.22 * np.sin(3.1 * x + k) * np.sin(2.7 * y + 2 * k)
    bumps += 0.14 * np.sin(5.3 * z + 3 * k) * np.cos(4.1 * x)
    bumps[-1] = bumps[0]  # close the surface
    points = np.stack([x, 0.82 * y, 0.62 * z], -1) * bumps[..., None] * radius
    points += [rock.x, rock.y, ground + 0.42 * radius]
    st = np.stack([u, v], -1).reshape(-1, 2) / 1.5
    create_mesh(stage, f"{path}/Rock", points.reshape(-1, 3), grid_faces(18, 12), materials.rock, st=st)
    s, lateral = road.project(rock.x, rock.y)
    for j in range(7):
        angle, away, size = rng.uniform(0.0, 2 * np.pi), rng.uniform(1.0, 2.6) * radius, rng.uniform(0.08, 0.22)
        beside = np.clip(lateral + away * math.sin(angle), -3.3, 3.3)
        x, y, z, _ = (float(value) for value in road.pose(s + away * math.cos(angle), beside))
        piece = UsdGeom.Sphere.Define(stage, f"{path}/Piece{j}")
        piece.CreateRadiusAttr(1.0)
        piece.AddTranslateOp().Set(Gf.Vec3d(x, y, z + 0.5 * size))
        piece.AddRotateZOp().Set(float(rng.uniform(0.0, 180.0)))
        piece.AddScaleOp().Set(Gf.Vec3f(1.3 * size, size, 0.7 * size))
        bind(stage, f"{path}/Piece{j}", materials.rock)
