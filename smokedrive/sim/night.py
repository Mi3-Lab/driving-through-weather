"""Lamps and exposure of the night scenes."""

import math
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

from smokedrive.sim.render_settings import set_renderer
from smokedrive.sim.road_users import RoadUsers
from smokedrive.weather.night_light import HEADLIGHTS, LINEAR_IMAGE_SCALE, low_beam

LAMP_WIDTH, LAMP_HEIGHT = 0.20, 0.09  # of tail, brake and hazard lamps, in metres
BEACON_RADIUS = 0.07
LINEAR = 1  # number of the renderer's tone curve that leaves the image linear


def linear_images(film_iso: float):
    """Let the renderer write linear images; `film_iso` is the sensitivity that daytime images would need."""
    set_renderer(
        {
            "post/histogram/enabled": False,
            "post/tonemap/op": LINEAR,
            "post/tonemap/filmIso": film_iso * LINEAR_IMAGE_SCALE,
        }
    )


def write_beam_file(path: Path) -> Path:
    """Write the shape of a low beam as an IES file, which lights in USD can use."""
    down, around = np.arange(0.0, 90.1, 1.0), np.arange(0.0, 360.1, 5.0)  # degrees from and around the axis of the lamp
    lines = [
        "IESNA:LM-63-2002",
        "[TEST] low beam",
        "TILT=NONE",
        f"1 -1 1 {len(down)} {len(around)} 1 2 0 0 0",
        "1.0 1.0 100",
        " ".join(f"{angle:.1f}" for angle in down),
        " ".join(f"{angle:.1f}" for angle in around),
    ]
    off_axis = np.radians(down)
    for angle in np.radians(around):
        pitch = np.arcsin(np.clip(np.sin(off_axis) * math.cos(angle), -1, 1))
        yaw = np.arctan2(np.sin(off_axis) * math.sin(angle), np.cos(off_axis))
        lines.append(" ".join(f"{1000.0 * value:.2f}" for value in low_beam(yaw, pitch, np)))
    path.write_text("\n".join(lines) + "\n")
    return path


def add_our_low_beams(stage: Usd.Stage, brightness: float, beam_file: Path, positions: tuple = HEADLIGHTS):
    """Switch on the headlights of our own car."""
    for k, position in enumerate(positions):
        lamp = UsdLux.SphereLight.Define(stage, f"/World/Ego/LowBeam{k}")
        lamp.CreateRadiusAttr(0.07)
        lamp.CreateColorAttr(Gf.Vec3f(1.0, 0.95, 0.86))
        lamp.CreateIntensityAttr(brightness)
        xform = UsdGeom.Xformable(lamp)
        xform.AddTranslateOp().Set(Gf.Vec3d(*position))
        xform.AddRotateYOp().Set(-90.0)  # lights shine along their -z axis
        _shape_beam(lamp.GetPrim(), beam_file)


def reshape_lamps(stage: Usd.Stage, road_users: RoadUsers, brightness: dict[str, float], beam_file: Path) -> list[dict]:
    """Make the lamps of the others look right in the dark, and list them for the weather.

    Tail, brake and hazard lamps become flat lamps just outside the body that shine away from it, or they would light up
    their own car. Headlights get the shape of a low beam and beacons move above the roof. `brightness` is given per
    kind of lamp, for all but the headlights as brightness times area.
    """
    area = {"red": math.pi * BEACON_RADIUS**2, "head": 1.0}
    for name, value in brightness.items():
        road_users.lamp_brightness[name] = value / area.get(name, LAMP_WIDTH * LAMP_HEIGHT)
    listed = []
    # The "radius" in this list is how large the weather draws a lamp into the camera image. It is larger than the lamp
    # in the stage, which is 0.05 m for a headlight, BEACON_RADIUS for a beacon and a flat rectangle for the others.
    for role, lamps in road_users.lamps.items():
        for k, (name, lamp) in enumerate(lamps):
            position, radius = Gf.Vec3d(UsdGeom.Xformable(lamp).GetOrderedXformOps()[0].Get()), 0.16
            if name == "head":
                position[0] += 0.10
                radius = 0.10
                _shape_headlight(lamp, position, beam_file)
            elif name == "red":
                position[2] += 0.32
                radius = 0.14
                _place(lamp, position, BEACON_RADIUS)
            else:
                at_the_front = position[0] > 0
                position[0] += 0.13 if at_the_front else -0.13
                lamps[k] = name, _flat_lamp(stage, lamp, position, at_the_front)
            listed.append({"role": role, "name": name, "position": list(position), "radius": radius})
    return listed


def _shape_headlight(lamp: UsdLux.SphereLight, position: Gf.Vec3d, beam_file: Path):
    """Turn a lamp into a low beam."""
    _place(lamp, position, 0.05)
    UsdGeom.Xformable(lamp).GetOrderedXformOps()[1].Set(-90.0)
    _shape_beam(lamp.GetPrim(), beam_file)


def _place(lamp: UsdLux.SphereLight, position: Gf.Vec3d, radius: float):
    """Move a round lamp, give it another size and let the cameras see it."""
    UsdGeom.Xformable(lamp).GetOrderedXformOps()[0].Set(position)
    lamp.GetRadiusAttr().Set(radius)
    show(lamp.GetPrim())


def _flat_lamp(stage: Usd.Stage, old: UsdLux.SphereLight, position: Gf.Vec3d, at_the_front: bool) -> UsdLux.RectLight:
    """Replace a round lamp by a flat one that shines forwards or backwards."""
    path = old.GetPath()
    lamp = UsdLux.RectLight.Define(stage, path.GetParentPath().AppendChild(f"flat_{path.name}"))
    lamp.CreateWidthAttr(LAMP_HEIGHT)  # its width becomes vertical when it is turned
    lamp.CreateHeightAttr(LAMP_WIDTH)
    lamp.CreateColorAttr(old.GetColorAttr().Get())
    lamp.CreateIntensityAttr(0.0)
    xform = UsdGeom.Xformable(lamp)
    xform.AddTranslateOp().Set(position)
    xform.AddRotateYOp().Set(-90.0 if at_the_front else 90.0)
    show(lamp.GetPrim())
    old.GetPrim().SetActive(False)
    return lamp


def show(lamp: Usd.Prim):
    """Let the cameras see a lamp itself and not only its light."""
    lamp.CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(True)


def _shape_beam(lamp: Usd.Prim, beam_file: Path):
    """Give a lamp the shape of a low beam."""
    beam = UsdLux.ShapingAPI.Apply(lamp)
    beam.CreateShapingConeAngleAttr(85.0)
    beam.CreateShapingConeSoftnessAttr(0.05)
    beam.CreateShapingIesFileAttr().Set(Sdf.AssetPath(str(beam_file)))
    beam.CreateShapingIesNormalizeAttr().Set(False)
