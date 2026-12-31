"""Small corrections to the materials of the 3D vehicles, which look wrong in bright sun."""

from pxr import Gf, Usd, UsdShade

from smokedrive.sim.usd import FLOAT

BRIGHTEST_PAINT = 0.55  # share of light that white car paint reflects
LAMP_RED, LENS_RED = (0.42, 0.012, 0.010), (0.20, 0.006, 0.008)
GLOWING_RED = (1.0, 0.03, 0.02)


def correct_vehicle_paint(stage: Usd.Stage, path: str = "/World/Actors", paint: bool = True):
    """Make pink rear lamps red and, if `paint` is set, white cars look painted instead of glowing."""
    root = stage.GetPrimAtPath(path)
    if not root:
        return
    for prim in list(Usd.PrimRange(root)):
        if prim.IsInstance():
            prim.SetInstanceable(False)
    for prim in Usd.PrimRange(root):
        if prim.GetTypeName() == "Shader":
            shader = UsdShade.Shader(prim)
            if paint:
                _correct_paint(shader)
            _correct_lamps(shader)


def _correct_paint(shader: UsdShade.Shader):
    """Darken very bright paint a little and make it shiny."""
    colour = _value(shader, "base_color_factor")
    if colour is None or _value(shader, "alpha_mode") or _has_image(shader, "base_color_texture"):
        return
    if (_value(shader, "metallic_factor") or 0.0) > 0.5:
        return
    brightness = 0.2126 * colour[0] + 0.7152 * colour[1] + 0.0722 * colour[2]
    if brightness > 0.45:
        shader.GetInput("base_color_factor").Set(Gf.Vec3f(colour) * min(1.0, BRIGHTEST_PAINT / brightness))
        for name, value in (("roughness", 0.35), ("clearcoat", 1.0), ("clearcoat_roughness", 0.05)):
            shader.CreateInput(f"{name}_factor", FLOAT).Set(value)
    elif (_value(shader, "clearcoat_factor") or 0.0) > 0.5 and (_value(shader, "roughness_factor") or 0.0) > 0.45:
        shader.GetInput("roughness_factor").Set(0.45)


def _correct_lamps(shader: UsdShade.Shader):
    """Make lamp glasses dark red, and everything else that is pink lamp red."""
    name = shader.GetPath().name.lower()
    colour = _value(shader, "base_color_factor")
    is_lamp = any(word in name for word in ("light", "lamp", "tail", "brake"))
    is_reddish = colour is not None and colour[0] > 0.5 and colour[1] < 0.25 and colour[2] < 0.35
    if is_lamp and is_reddish and not _has_image(shader, "base_color_texture"):
        shader.GetInput("base_color_factor").Set(Gf.Vec3f(*LENS_RED))
        if _value(shader, "alpha_mode"):
            shader.GetInput("alpha_mode").Set(0)
    for paint in shader.GetInputs():
        key = paint.GetBaseName()
        value = paint.Get() if "color" in key or "emissive" in key else None
        if not isinstance(value, (Gf.Vec3f, Gf.Vec4f)) or not _is_pink(value):
            continue
        if _has_image(shader, key.replace("_factor", "_texture").replace("_constant", "_texture")):
            continue  # the colour only tints an image
        red = GLOWING_RED if "emis" in key else LAMP_RED
        paint.Set(Gf.Vec3f(*red) if len(value) == 3 else Gf.Vec4f(*red, value[3]))


def _is_pink(colour: Gf.Vec3f) -> bool:
    """Tell whether a colour is pink."""
    return colour[0] > 0.45 and colour[2] > 0.30 and colour[1] < 0.55 * min(colour[0], colour[2])


def _value(shader: UsdShade.Shader, name: str):
    """Get an input of a material, or None if it does not have it."""
    found = shader.GetInput(name)
    return found.Get() if found else None


def _has_image(shader: UsdShade.Shader, name: str) -> bool:
    """Tell whether an image is used for this input."""
    found = shader.GetInput(name)
    if not found:
        return False
    file = found.Get()
    return found.HasConnectedSource() or (file is not None and str(file) not in ("", "@@"))
