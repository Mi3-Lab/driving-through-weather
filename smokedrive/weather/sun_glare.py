"""What the sun does inside the camera: a veil over the image, rays around the disc and faint lens reflections."""

import math

import torch
import torch.nn.functional as F

from smokedrive.imaging import gaussian_blur, pixel_grid

STRENGTH = 2.0
# where between the sun and the image centre each reflection lies, its radius (share of the width), colour and strength
REFLECTIONS = (
    (0.42, 0.030, (0.25, 0.9, 0.45), 0.030),
    (0.85, 0.060, (0.9, 0.4, 0.8), 0.016),
    (1.45, 0.022, (0.4, 0.6, 1.0), 0.035),
    (1.9, 0.090, (1.0, 0.75, 0.4), 0.010),
    (-0.35, 0.016, (0.8, 0.9, 0.5), 0.03),
)


def windscreen_dirt(shape: tuple[int, int], seed: int, device: torch.device) -> torch.Tensor:
    """Make the pattern of dirt on the windscreen in front of one camera (H, W), about 1 on average."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    height, width = shape
    smears = F.interpolate(torch.rand(1, 1, 9, 16, generator=generator), size=shape, mode="bicubic")[0, 0]
    specks = (torch.rand(1, height // 4, width // 4, generator=generator) > 0.992).float()
    specks = F.interpolate(gaussian_blur(specks, 1.2)[None], size=shape, mode="bilinear")[0, 0]
    return (0.55 + 0.9 * smears.clamp(0, 1) + 2.2 * specks).to(device)


def glare(
    cos_sun: torch.Tensor,
    is_sky: torch.Tensor,
    dirt: torch.Tensor,
    veil_share: torch.Tensor,
    sun_colour: torch.Tensor,
    amount: float,
) -> torch.Tensor | None:
    """Get the light (H, W, 3) that the sun adds to an image, or None if it is too little.

    veil_share   where the sun reaches the windscreen, 0 to 1 per pixel
    amount       how strong the glare of the condition is, times the share of sunlight that gets through the air
    """
    height, width = cos_sun.shape
    nearest = int(torch.argmax(cos_sun))
    py, px = divmod(nearest, width)
    in_frame = float(cos_sun.reshape(-1)[nearest]) > math.cos(math.radians(1.0))
    visible = 1.0
    if in_frame:
        visible = float(is_sky[max(0, py - 5) : py + 6, max(0, px - 5) : px + 6].float().mean())
    strength = amount * (0.15 + 0.85 * visible) * STRENGTH
    if strength < 1e-3:
        return None
    angle = torch.rad2deg(torch.acos(cos_sun.clamp(-1, 1)))
    veil = 9.2 / (angle + 0.4) ** 3 + 1.5 / (angle + 1.0) ** 2
    veil = veil + 0.028 * dirt * veil_share * (1 + 3.0 * torch.exp(-angle / 30.0))
    light = veil[..., None] * sun_colour * strength
    if in_frame and visible > 0.2:
        y, x = pixel_grid(height, width, cos_sun.device)
        dx, dy = x - px, y - py
        r = torch.sqrt(dx * dx + dy * dy) + 1.0
        phi = torch.atan2(dy, dx)
        star = 0.0
        for blade in range(7):  # short, soft and uneven rays of a seven-blade iris
            share = 0.5 + 0.5 * math.sin(3.1 * blade + 1.0) ** 2
            star = star + torch.exp(-((torch.sin(phi - 0.2 - blade * math.pi / 7.0) / 0.03) ** 2)) * share
        rays = star * torch.exp(-r / (0.045 * width)) * 3.0 / (1 + r / 10.0)
        light = light + rays[..., None] * sun_colour * strength * visible
        for place, radius, colour, brightness in REFLECTIONS:
            cx, cy = px + place * (width / 2.0 - px), py + place * (height / 2.0 - py)
            rr = torch.sqrt((x - cx) ** 2 + (y - cy) ** 2) / (radius * width)
            ring = ((1.0 - rr) / 0.08).clamp(0, 1) * (0.55 + 0.45 * rr.clamp(0, 1) ** 4)
            tint = torch.tensor(colour, device=cos_sun.device)
            light = light + ring[..., None] * tint * brightness * 0.4 * strength * visible
    return light
