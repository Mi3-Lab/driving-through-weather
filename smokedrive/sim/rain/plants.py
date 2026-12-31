"""Trees, shrubs and grass from NVIDIA's library, scattered in bands along the road."""

import numpy as np
from pxr import Usd, UsdShade

from smokedrive.scenes.rain_road import RainRoad
from smokedrive.sim.usd import (
    BARK_WORDS,
    FLOAT,
    NVIDIA_ASSETS,
    reference_models,
    scatter,
    shader_name,
    tone,
)

VEGETATION = f"{NVIDIA_ASSETS}/Assets/Vegetation"


def scatter_band(
    road: RainRoad,
    rng: np.random.Generator,
    first: float,
    last: float,
    near: float,
    far: float,
    per_square_metre: float,
    power: float = 1.0,
) -> tuple:
    """Pick random places on both sides of the road between the offsets `near` and `far`.

    Returns x, y, height of the ground, distance and offset of each place.
    """
    sides = np.array([-1.0, 1.0])
    n = int(per_square_metre * (last - first) * (far - near) * len(sides))
    s = rng.uniform(first, last, n)
    side = rng.choice(sides, n)
    lateral = side * (near + (far - near) * rng.random(n) ** power)
    x, y, _, _ = road.pose(s, lateral)
    return x, y, road.ground_height(s, lateral), s, lateral


def add_plants(
    stage: Usd.Stage,
    path: str,
    models: list[str],
    positions: np.ndarray,
    heights: np.ndarray,
    which: np.ndarray,
    yaws: np.ndarray,
):
    """Plant copies of library models, given by their paths below the vegetation folder, with the given heights."""
    urls = [f"{VEGETATION}/{name}.usd" for name in models]
    loaded = reference_models(stage, path, urls, [1.0] * len(urls))
    if len(positions):
        scatter(stage, path, loaded, which % len(loaded), positions, heights, yaws)


def tone_down(stage: Usd.Stage, wet: bool):
    """Make the plants darker, because the library's are bright green; wet leaves also shine."""
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Shader" or not prim.GetPath().pathString.startswith("/World/Veg"):
            continue
        shader = UsdShade.Shader(prim)
        name = shader_name(shader)
        bark = any(word in name for word in BARK_WORDS)
        brightness = (0.55 if bark else 0.62) * (0.62 if wet else 1.0)
        tone(shader, brightness, 0.28 if wet else 0.12, (0.86, 0.95, 0.88))
        if wet:
            shader.CreateInput("reflection_roughness_constant", FLOAT).Set(0.32)
