"""The sky of the desert and the farm road, computed for every pixel: clear day, low sun, or night with stars."""

import math

import torch

from smokedrive.smoke.noise import smoothstep
from smokedrive.weather.air_noise import lattice_random, value_noise_2d

SUN_DISC = 260.0  # brightness of the sun itself, far above white
STARS = 420.0  # cells per radian in which a star may be


def day_sky(
    directions: torch.Tensor, cos_sun: torch.Tensor, sun_colour: torch.Tensor, low_sun: bool, seed: int
) -> torch.Tensor:
    """Get the colour of the sky by day in every direction, with thin clouds, the glow around the sun and the sun."""
    device = directions.device
    up = directions[..., 2].clamp(0, 1)
    towards_horizon = ((1 - up) ** 2.4)[..., None]
    zenith = torch.tensor((0.16, 0.25, 0.46) if low_sun else (0.17, 0.30, 0.60), device=device)
    horizon = torch.tensor((0.80, 0.68, 0.56) if low_sun else (0.66, 0.74, 0.84), device=device)
    colour = zenith + (horizon - zenith) * towards_horizon
    # a thin, streaky sheet of cloud on a plane above the camera
    height = directions[..., 2].clamp(min=0.0)
    u, v = directions[..., 0] / (height + 0.14), directions[..., 1] / (height + 0.14)
    shift = float(seed)
    density = (
        0.50 * value_noise_2d(u * 0.9 + shift, v * 0.33, 21)
        + 0.25 * value_noise_2d(u * 2.3, v * 0.9 + shift, 22)
        + 0.15 * value_noise_2d(u * 5.6, v * 2.4, 23)
        + 0.10 * value_noise_2d(u * 13.0, v * 6.0, 24)
    )
    cloud = smoothstep((density - 0.51) / 0.24) * 0.62 * smoothstep(height / 0.07)
    cloud_colour = torch.tensor((0.98, 0.78, 0.60) if low_sun else (0.93, 0.94, 0.96), device=device)
    colour = colour * (1 - cloud[..., None]) + cloud_colour * cloud[..., None]
    angle = torch.acos(cos_sun.clamp(-1, 1))
    halo = (
        1.0 * torch.exp(-angle / math.radians(3.0))
        + 0.24 * torch.exp(-angle / math.radians(13.0))
        + 0.06 * torch.exp(-angle / math.radians(42.0))
    )
    colour = colour + halo[..., None] * sun_colour * (2.4 if low_sun else 1.1)
    disc = ((math.radians(0.30) - angle) / math.radians(0.05)).clamp(0, 1)
    return colour + disc[..., None] * sun_colour * SUN_DISC


def night_sky(directions: torch.Tensor, town: torch.Tensor) -> torch.Tensor:
    """Get the colour of the night sky, with stars and the glow of a town towards `town`, a direction on the ground."""
    device = directions.device
    up = directions[..., 2].clamp(0, 1)
    towards_horizon = torch.exp(-up / 0.10)[..., None]
    zenith = torch.tensor((0.0009, 0.0011, 0.0018), device=device)
    horizon = torch.tensor((0.0030, 0.0029, 0.0032), device=device)
    colour = zenith * (1 - towards_horizon) + horizon * towards_horizon
    flat = directions[..., :2] / directions[..., :2].norm(dim=-1, keepdim=True).clamp(min=1e-4)
    near = (flat @ town).clamp(-1, 1)
    glow = torch.exp(-up / 0.055) * (0.25 + 0.75 * torch.exp(-(1 - near) / 0.10))
    colour = colour + glow[..., None] * torch.tensor((0.0150, 0.0105, 0.0058), device=device)
    across = torch.floor(torch.atan2(directions[..., 1], directions[..., 0]) * STARS).long()
    above = torch.floor(torch.asin(directions[..., 2].clamp(-1, 1)) * STARS).long()
    star = lattice_random(across, above, 91)
    return colour + ((star > 0.9992).float() * (star - 0.9992) * 120.0 * (up > 0.04))[..., None]
