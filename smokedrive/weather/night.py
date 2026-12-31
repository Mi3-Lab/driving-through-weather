"""Night images: a fixed exposure, and which pixels are lamps.

At night the simulator writes linear images with a low sensitivity (see sim/night.py), so that lamps are not clipped too
early. The weather is computed on these linear colours, and `expose` turns them into what a camera shows.
"""

import math

import numpy as np
import torch

from smokedrive.imaging import luma_of, srgb_to_linear
from smokedrive.scenes.actors import ActorState
from smokedrive.smoke.camera import Camera
from smokedrive.weather.night_light import LINEAR_IMAGE_SCALE

CAMERA_GAIN = 1.15

# The renderer clips lamps to white, but their colours are known.
LAMP_COLOURS = {
    "hazard": (1.0, 0.55, 0.05),
    "tail": (1.0, 0.04, 0.02),
    "brake": (1.0, 0.04, 0.02),
    "red": (1.0, 0.05, 0.02),
    "head": (1.0, 0.93, 0.80),
    "street": (1.0, 0.86, 0.66),
}
FARTHEST_LAMP = 900.0


def linear_colours(rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    """Get the linear colours (H, W, 3) of a night image; 1.0 is what would be white in a daytime image."""
    return srgb_to_linear(rgb, device).reshape(*rgb.shape) / LINEAR_IMAGE_SCALE


def expose(image: torch.Tensor, exposure: float, white: float) -> torch.Tensor:
    """Apply the exposure and compress bright colours (3, H, W); `white` is the brightness that becomes white."""
    x = image.clamp(min=0) * exposure
    luma = luma_of(x[0], x[1], x[2]).clamp(min=1e-6)
    shown = luma * (1.0 + luma / (white * white)) / (1.0 + luma)
    towards_white = ((shown - 0.55) / 0.45).clamp(0, 1) ** 2 * 0.75
    return (x * (shown / luma) * (1 - towards_white) + shown * towards_white).clamp(min=0)


def night_camera(shape: tuple[int, int], seed: int, device: torch.device) -> Camera:
    """Create a camera that does not adjust its exposure."""
    return Camera(shape, seed=seed, gain_range=(CAMERA_GAIN, CAMERA_GAIN), device=device)


def lit_lamps(lamps: list[dict], actors: list[ActorState]) -> np.ndarray:
    """Get place, radius and colour (N, 7) in the world of all lamps that are on, from the list of the world."""
    everyone = {actor.role: actor for actor in actors}
    rows = []
    for lamp in lamps:
        x, y, z = lamp["position"]
        if lamp["role"]:
            actor = everyone.get(lamp["role"])
            if actor is None or not actor.lights.get(lamp["name"]):
                continue
            cos, sin = math.cos(actor.yaw), math.sin(actor.yaw)
            x, y, z = actor.x + cos * x - sin * y, actor.y + sin * x + cos * y, actor.z + z
        rows.append((x, y, z, lamp["radius"], *LAMP_COLOURS[lamp["name"]]))
    return np.array(rows, np.float32).reshape(-1, 7)


def lamp_pixels(
    lamps: np.ndarray, eye: torch.Tensor, rays: torch.Tensor, distance: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Find out how much each pixel is a lamp (H, W), and the colour of that lamp (H, W, 3).

    A pixel belongs to a lamp if its ray passes close by and nothing nearer is in the way.
    """
    height, width = distance.shape
    share = torch.zeros(height, width, device=distance.device)
    colour = torch.ones(height, width, 3, device=distance.device)
    if not len(lamps):
        return share, colour
    lamps = torch.as_tensor(lamps, device=distance.device)
    towards = lamps[:, :3] - eye
    far = towards.norm(dim=1).clamp(min=0.3)
    towards = towards / far[:, None]
    in_view = (far < FARTHEST_LAMP) & ((towards @ rays[height // 2, width // 2]) > -0.25)
    for k in torch.nonzero(in_view).flatten().tolist():
        size = float(lamps[k, 3] / far[k]) + 0.0022
        off = (rays - towards[k]).norm(dim=-1)
        here = ((size - off) / (0.45 * size)).clamp(0, 1) * (distance > float(far[k]) - 1.2)
        colour = torch.where((here > share)[..., None], lamps[k, 4:7], colour)
        share = torch.maximum(share, here)
    return share, colour
