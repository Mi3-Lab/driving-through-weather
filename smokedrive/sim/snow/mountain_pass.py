"""Guardrail, snow poles and bend signs of the mountain pass."""

import numpy as np
from pxr import Usd

from smokedrive.scenes.snow_road import AlpineRoad, fbm
from smokedrive.sim.snow.materials import Materials
from smokedrive.sim.snow.roadside import add_rods, add_signs, beside, every
from smokedrive.sim.usd import add_boxes, create_mesh

RAIL = -4.92  # offset of the guardrail from the centre line
# the bent steel of the rail: towards the road, height
RAIL_PROFILE = ((0.0, 0.47), (0.045, 0.53), (0.0, 0.59), (0.045, 0.65), (0.0, 0.71), (0.0, 0.78))
TIGHT_BEND = 300.0  # metres of radius below which a bend gets signs


def add_roadside(stage: Usd.Stage, road: AlpineRoad, materials: Materials):
    """Add everything along the road."""
    add_guardrail(stage, road, materials)
    add_snow_poles(stage, road, materials)
    add_bend_signs(stage, road, materials)


def add_guardrail(stage: Usd.Stage, road: AlpineRoad, materials: Materials):
    """Add the guardrail above the drop, with snow on top."""
    s = road.s
    start = np.flatnonzero(road.rail_right[:-1] & road.rail_right[1:])

    def add_steel_or_snow(name: str, lines: list[np.ndarray], material: str):
        """Connect lines along the road to one surface, wherever there is a rail."""
        n = len(lines)
        points = np.stack(lines, 1).reshape(-1, 3)
        first = [start * n + k for k in range(n - 1)]
        faces = np.concatenate([np.stack([a, a + n, a + n + 1, a + 1], 1) for a in first])
        create_mesh(stage, f"/World/Props/{name}", points, faces, materials[material])

    add_steel_or_snow("RailBeam", [beside(road, s, RAIL + out, up) for out, up in RAIL_PROFILE], "steel")
    snow = 0.78 + 0.035 + 0.05 * fbm(s, np.zeros(len(s)), 1.6, 2, 61)
    outline = ((-0.03, 0.775), (0.02, snow), (0.075, 0.775))
    add_steel_or_snow("RailSnow", [beside(road, s, RAIL + out, up) for out, up in outline], "far_snow")
    posts = s[road.rail_right][::2]
    heading = road.centre_line(posts)[3]
    add_boxes(
        stage,
        "/World/Props/RailPosts",
        materials["steel"],
        beside(road, posts, RAIL - 0.10, 0.36),
        (0.15, 0.11, 0.78),
        heading,
    )


def add_snow_poles(stage: Usd.Stage, road: AlpineRoad, materials: Materials):
    """Add the orange poles that show the plough where the road ends."""
    for name, side in (("L", 1), ("R", -1)):
        s = every(road, 20.0, start=5.0 if side > 0 else 15.0, jitter=0.5, seed=3 + side)
        edge = side * (road.paved + 0.28)
        size, top = (0.055, 0.055, 2.5), (0.062, 0.062, 0.22)
        add_rods(stage, f"/World/Props/Poles{name}", materials["orange"], beside(road, s, edge, 1.25), size)
        add_rods(stage, f"/World/Props/PoleTops{name}", materials["black"], beside(road, s, edge, 2.42), top)


def add_bend_signs(stage: Usd.Stage, road: AlpineRoad, materials: Materials):
    """Add arrows on the outside of tight bends and a warning sign before each of them."""
    curvature = np.gradient(np.unwrap(road.heading), road.s)
    tight = np.abs(curvature) > 1.0 / TIGHT_BEND
    arrows = road.s[tight][::30]
    left = np.interp(arrows, road.s, curvature) > 0
    size, right_side, left_side = (0.45, 0.6), -(road.paved + 1.25), road.paved + 1.9
    add_signs(stage, "ChevL", road, arrows[left], right_side, materials, size, 1.35, "sign_chev_l")
    add_signs(stage, "ChevR", road, arrows[~left], left_side, materials, size, 1.35, "sign_chev_r")
    warnings = road.s[np.flatnonzero(tight[1:] & ~tight[:-1]) + 1] - 70.0
    offset = -(road.paved + 1.3)
    add_signs(stage, "CurveWarn", road, warnings, offset, materials, (0.9, 0.9), 1.6, "sign_curve", diamond=True)
