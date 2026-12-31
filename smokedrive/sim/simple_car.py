"""A car made of boxes, for the scenes on the country road."""

from pxr import Gf, Usd, UsdGeom

from smokedrive.sim.usd import add_box, bind, pbr_material

WHEEL_RADIUS, WHEEL_WIDTH = 0.34, 0.24

# name, size and middle of each part, and its colour; x points forward
PARTS = (
    ("Body", (4.5, 1.85, 0.65), (0.0, 0.0, 0.67), "paint"),
    ("Cabin", (2.25, 1.65, 0.60), (-0.15, 0.0, 1.18), "paint"),
    ("Windshield", (0.035, 1.50, 0.43), (1.00, 0.0, 1.22), "glass"),
    ("RearWindow", (0.035, 1.50, 0.43), (-1.29, 0.0, 1.22), "glass"),
    ("FrontBumper", (0.12, 1.80, 0.18), (2.27, 0.0, 0.46), "dark"),
    ("RearBumper", (0.12, 1.80, 0.18), (-2.27, 0.0, 0.46), "dark"),
    ("Grille", (0.04, 0.95, 0.22), (2.29, 0.0, 0.55), "dark"),
    ("Plate", (0.025, 0.40, 0.13), (-2.34, 0.0, 0.54), "white"),
)
PARTS_ON_BOTH_SIDES = (
    ("Headlamp", (0.04, 0.36, 0.16), (2.275, 0.59, 0.70), "white"),
    ("RearLamp", (0.04, 0.36, 0.16), (-2.275, 0.59, 0.70), "red"),
    ("SideWindow", (1.85, 0.025, 0.35), (-0.15, 0.835, 1.24), "glass"),
    ("Sill", (2.7, 0.08, 0.12), (-0.05, 0.90, 0.45), "dark"),
    ("Mirror", (0.25, 0.20, 0.15), (0.75, 0.97, 1.07), "dark"),
)
PILOT_CAR_SIGN = (
    ("LightBase", (0.35, 1.15, 0.07), (0.0, 0.0, 1.55), "dark"),
    ("Lights", (0.32, 1.05, 0.12), (0.0, 0.0, 1.64), "amber"),
    ("Board", (0.12, 1.25, 0.34), (-0.15, 0.0, 1.88), "amber"),
)
COLOURS = {
    "glass": (0.08, 0.16, 0.19),
    "dark": (0.035, 0.04, 0.045),
    "white": (0.84, 0.84, 0.76),
    "red": (0.65, 0.025, 0.02),
    "amber": (1.0, 0.48, 0.02),
}


def add_simple_car(stage: Usd.Stage, path: str, paint: tuple[float, float, float], pilot: bool):
    """Add a car that stands on the ground at the origin. A pilot car has a sign on its roof."""
    UsdGeom.Xform.Define(stage, path)
    materials = {
        name: pbr_material(
            stage,
            f"{path}/Looks/{name}",
            diffuse_color_constant=colour,
            reflection_roughness_constant=0.3 if name in ("paint", "glass") else 0.85,
        )
        for name, colour in {"paint": paint, **COLOURS}.items()
    }
    parts = [*PARTS, *(PILOT_CAR_SIGN if pilot else ())]
    for name, size, (x, y, z), colour in PARTS_ON_BOTH_SIDES:
        parts += [(f"{name}Left", size, (x, y, z), colour), (f"{name}Right", size, (x, -y, z), colour)]
    for name, size, middle, colour in parts:
        add_box(stage, f"{path}/{name}", size, materials[colour], middle)
    for k, (x, y) in enumerate(((1.45, 0.94), (1.45, -0.94), (-1.45, 0.94), (-1.45, -0.94))):
        wheel = UsdGeom.Cylinder.Define(stage, f"{path}/Wheel{k}")
        wheel.CreateRadiusAttr(WHEEL_RADIUS)
        wheel.CreateHeightAttr(WHEEL_WIDTH)
        wheel.CreateAxisAttr("Y")
        wheel.AddTranslateOp().Set(Gf.Vec3d(x, y, WHEEL_RADIUS))
        bind(stage, f"{path}/Wheel{k}", materials["dark"])
