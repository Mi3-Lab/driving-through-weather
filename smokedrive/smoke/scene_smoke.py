"""Creates the smoke and the cameras of a run, which depend on the kind of road."""

from dataclasses import replace

import torch

from smokedrive.scenes.base import Scene
from smokedrive.scenes.light import LIGHTS
from smokedrive.smoke.base import Smoke
from smokedrive.smoke.camera import Camera, CityCamera, HighwayCamera
from smokedrive.smoke.country_smoke import CountrySmoke
from smokedrive.smoke.highway_smoke import HighwaySmoke
from smokedrive.smoke.mountain_smoke import DatasetSmoke, PaperSmoke

# Exposure of the cameras in the city. Under thicker smoke there is less light.
CITY_GAIN = {"clear": 1.0, "600m": 1.6, "300m": 1.8, "150m": 2.2, "150m_ground": 1.35, "90m": 2.6}
CITY_GAIN_THICK = 3.0
CITY_GAIN_BANK = 1.15, 2.4  # outside and inside a smoke bank


def make(
    scene: Scene, condition: str, look: str = "dataset", seed: int = 0, device: str | torch.device = "cuda"
) -> Smoke | None:
    """Create the smoke of a run, or None if its images need nothing added."""
    if look == "paper" and (scene.family != "mountain" or condition not in ("clear", "smoke")):
        raise ValueError("the paper look only has the mountain scenes with their own smoke; use look='dataset'")
    if scene.family == "highway":
        return HighwaySmoke(scene, condition, seed, device)
    if scene.family == "country":
        return CountrySmoke(scene, condition, seed, device)
    if condition == "clear":
        return None
    return PaperSmoke(scene, seed, device) if look == "paper" else DatasetSmoke(scene, condition, seed, device)


def make_camera(
    scene: Scene,
    condition: str,
    shape: tuple[int, int],
    smoke: Smoke | None = None,
    seed: int = 0,
    device: str | torch.device = "cuda",
) -> Camera:
    """Create the model of one camera. In the city its exposure depends on the smoke."""
    if scene.family == "highway":
        light = LIGHTS[scene.script.light]
        return HighwayCamera(shape, light, mute_strong_colours=condition != "clear", seed=seed, device=device)
    if scene.family == "country":
        light = LIGHTS[scene.script.light]
        if condition != "clear":
            light = replace(light, saturation=0.72, white_balance=(1.0, 1.0, 1.0))
        return HighwayCamera(shape, light, mute_strong_colours=False, seed=seed, device=device)
    if scene.family == "city":

        def gain() -> float:
            """Get the exposure for the smoke around the car."""
            if smoke and smoke.bank:
                outside, inside = CITY_GAIN_BANK
                return outside + (inside - outside) * smoke.inside
            return CITY_GAIN.get(condition, CITY_GAIN_THICK)

        return CityCamera(shape, gain, seed=seed, device=device)
    return Camera(shape, seed=seed, device=device)
