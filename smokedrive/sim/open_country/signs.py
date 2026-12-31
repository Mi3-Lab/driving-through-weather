"""Signs, roadside markers and reflectors.

Reflectors light up in our low beams at night: the renderer cannot send light back to where it came from, so their
brightness is computed for every step from where our car is.
"""

import math

import numpy as np
from pxr import Usd

from smokedrive.scenes.open_country_road import OpenRoad, Sign
from smokedrive.sim.open_country.materials import Materials
from smokedrive.sim.open_country.shapes import add_model_part, add_post
from smokedrive.sim.usd import create_mesh, scatter
from smokedrive.weather.night_light import HEADLIGHTS, low_beam

LOW_BEAM = 6.0e6  # brightness of each of our headlights
LAMP_STRENGTH = LOW_BEAM * math.pi * 0.07**2  # of one of our low beams
REFLECTED = 0.3
BRIGHTEST = 1.0
SIGN_SIZES = {
    "speed": (0.76, 0.91),
    "guide": (3.6, 1.8),
    "warn": (1.2, 1.2),
    "mile": (0.3, 0.9),
    "chevron": (0.46, 0.61),
}


class Reflectors:
    """All reflecting surfaces of a road."""

    def __init__(self, stage: Usd.Stage, road: OpenRoad, materials: Materials):
        """Start with none."""
        self.stage, self.road, self.materials = stage, road, materials
        self.items = []  # place, function that makes it shine, colour, strength, facing (1 or -1), heading of the road
        self.lit = set()

    def add(self, place: np.ndarray, shine, colour: tuple, strength: float, facing: int, heading: float):
        """Remember a surface that reflects; `facing` 1 means towards traffic in our direction."""
        self.items.append((place, shine, colour, strength, facing, heading))

    def add_marker(
        self,
        name: str,
        s: float,
        lateral: float,
        height: float,
        size: tuple[float, float],
        colour: tuple,
        strength: float,
        tilt: float = 0.0,
        facing: int = 1,
    ):
        """Add a small reflector of a width and height, `height` above the road."""
        width, tall = size
        x, y, z, heading = (float(v) for v in self.road.pose(s, lateral))
        left = np.array([-math.sin(heading), math.cos(heading), 0.0]) * width / 2
        lean = math.sin(tilt) * facing
        up = np.array([math.cos(heading) * lean, math.sin(heading) * lean, math.cos(tilt)]) * tall
        centre = np.array([x, y, z + height])
        corners = [centre - left, centre + left, centre + left + up, centre - left + up]
        material, shine = self.materials.make(f"reflector_{name}", tuple(0.5 * c for c in colour), 0.4, glow="colour")
        create_mesh(self.stage, f"/World/Reflectors/{name}", corners, [(0, 1, 2, 3)], material)
        self.add(centre + up / 2, shine, colour, strength, facing, heading)

    def add_markers_on_posts(self, name: str, start: float, end: float, lateral: float, step: float, colour: tuple):
        """Add white posts with a reflector every `step` metres."""
        s = np.arange(math.ceil(start / step) * step, end, step)
        if not len(s):
            return
        root = f"/World/Props/{name}"
        post = add_model_part(self.stage, f"{root}/Proto", self.materials["white"], (0.02, 0.09, 1.2), (0, 0, 0.6))
        x, y, z, heading = self.road.pose(s, lateral)
        ground = np.array([self.road.ground_z(a, b) for a, b in zip(x, y)])
        scatter(self.stage, root, [post], np.zeros(len(s)), np.stack([x, y, ground], 1), np.ones(len(s)), heading)
        for k, at in enumerate(s):
            height = float(ground[k] - z[k]) + 1.02
            self.add_marker(f"{name}_{k}", at, lateral, height, (0.08, 0.10), colour, 18.0)

    def update(self, car, extinction: float):
        """Set the brightness of every reflector for where our car is; `extinction` is that of fog, per metre."""
        points = np.array([item[0] for item in self.items])
        light = np.zeros(len(points))
        distance = np.zeros(len(points))
        cos, sin = math.cos(car.yaw), math.sin(car.yaw)
        for x, y, z in HEADLIGHTS:
            lamp = np.array([car.x + cos * x - sin * y, car.y + sin * x + cos * y, car.z + z])
            v = points - lamp
            ahead = v[:, 0] * cos + v[:, 1] * sin
            aside = -v[:, 0] * sin + v[:, 1] * cos
            d = np.linalg.norm(v, axis=1)
            yaw = np.arctan2(aside, np.maximum(ahead, 1e-3))
            pitch = np.arcsin(np.clip(v[:, 2] / np.maximum(d, 1e-3), -1, 1))
            light += np.where(ahead > 1.0, low_beam(yaw, pitch, np) / np.maximum(d, 2.0) ** 2, 0.0)
            distance += d / len(HEADLIGHTS)
        facing = np.array([item[4] for item in self.items])
        heading = np.array([item[5] for item in self.items])
        seen = (np.cos(heading - car.yaw) * facing > 0.3) & (distance < 420.0)
        brightness = REFLECTED * LAMP_STRENGTH * light * np.exp(-2.0 * extinction * distance) * seen
        changed = (brightness > 1e-4) | np.isin(np.arange(len(self.items)), list(self.lit))
        for k in np.flatnonzero(changed):
            _, shine, colour, strength, _, _ = self.items[k]
            value = float(min(brightness[k] * strength, BRIGHTEST))
            shine(*(value * c for c in colour))
            if brightness[k] > 1e-4:
                self.lit.add(int(k))
            else:
                self.lit.discard(int(k))


def add_signs(
    stage: Usd.Stage, road: OpenRoad, signs: list[Sign], materials: Materials, reflectors: Reflectors, bold: bool
):
    """Put up the signs, facing our traffic; `bold` picks the heavier lettering of the night clips."""
    for sign in signs:
        width, tall = SIGN_SIZES[sign.kind]
        x, y, z, heading = (float(v) for v in road.pose(sign.s, sign.lateral))
        if abs(sign.lateral) > road.gravel:
            z = float(road.ground_z(x, y))
        left = np.array([-math.sin(heading), math.cos(heading), 0.0])
        up = np.array([0.0, 0.0, 1.0])
        back = np.array([math.cos(heading), math.sin(heading), 0.0])
        diamond = sign.kind == "warn"
        height = max(sign.bottom, 0.3) + (tall * 0.7071 if diamond else tall / 2)
        centre = np.array([x, y, z + height])
        if diamond:  # a square turned by 45 degrees
            a, b = (-left + up) * 0.7071 * width / 2, (left + up) * 0.7071 * tall / 2
            corners = [centre - a - b, centre + a - b, centre + a + b, centre - a + b]
        else:
            a, b = left * width / 2, up * tall / 2
            corners = [centre + a - b, centre - a - b, centre - a + b, centre + a + b]
        image = f"sign_{sign.image}" + ("_bold" if bold and sign.kind != "chevron" else "")
        material, shine = materials.make(f"sign_{sign.name}", image, 0.35, glow="image")
        st = [(0, 0), (1, 0), (1, 1), (0, 1)]
        create_mesh(stage, f"/World/Signs/{sign.name}", corners, [(0, 1, 2, 3)], material, st)
        behind = np.asarray(corners) + back * 0.02
        create_mesh(stage, f"/World/Signs/{sign.name}_back", behind, [(0, 1, 2, 3)], materials["aluminium"])
        reflectors.add(centre, shine, (1, 1, 1), sign.reflects, 1, heading)
        for k, offset in enumerate([-width * 0.3, width * 0.3] if width > 2.0 else [0.0]):
            post = centre + left * offset + back * 0.05
            top = height + (0 if diamond else tall / 2)
            add_post(
                stage,
                f"/World/Signs/{sign.name}_post{k}",
                materials["steel"],
                post[0],
                post[1],
                (z - 0.2, z + top),
                0.05,
            )
