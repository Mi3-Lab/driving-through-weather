"""A low sun in the image: its disc, the glow around it, and what its light does inside the lens."""

import math

import torch

from smokedrive.imaging import pixel_grid

SUN_COLOUR = (1.0, 0.87, 0.68)
FLARE_COLOUR = (1.0, 0.90, 0.75)
PIXEL = 0.1  # degrees; a sun in the image is never further than this from the middle of a pixel
AIR_AROUND = 6.0  # degrees around the sun in which the air shines
# degrees beyond the edge of the image at which the sun has no effect any more; until there it fades
GLOW_REACH, FLARE_REACH = 10.0, 4.0
# reflections inside the lens: place on the line from the sun through the middle (1 is the middle), radius in pixels of
# an image that is 540 pixels high, strength, colour
GHOSTS = (
    (0.45, 13.0, 0.028, (0.55, 1.0, 0.70)),
    (0.85, 30.0, 0.016, (1.0, 0.75, 0.45)),
    (1.30, 9.0, 0.030, (0.60, 0.75, 1.0)),
    (1.65, 52.0, 0.012, (0.80, 0.60, 1.0)),
    (2.05, 20.0, 0.018, (1.0, 0.60, 0.80)),
)


def add_sun(
    image: torch.Tensor, rays: torch.Tensor, is_sky: torch.Tensor, sun: torch.Tensor, brightness: torch.Tensor
) -> torch.Tensor:
    """Add the sun to an image (3, H, W); `sun` is the direction to it and `brightness` that of a white surface."""
    _, height, width = image.shape
    angle = torch.acos((rays @ sun).clamp(-1, 1))
    nearest = int(torch.argmin(angle))
    outside = max(math.degrees(float(angle[nearest])) - PIXEL, 0.0)  # degrees between the sun and the edge of the image
    fade = max(1.0 - outside / GLOW_REACH, 0.0)
    visible = fade * _share_of_sky(is_sky, angle, 1.2 + outside)  # 0 behind a hill
    around = fade * _share_of_sky(is_sky, angle, AIR_AROUND + outside)
    disc = ((math.radians(0.36) - angle) / math.radians(0.16)).clamp(0, 1) * is_sky
    glow = torch.exp(-angle / math.radians(2.2)) * 7.0 * visible
    # this light comes from the air around the sun, which a sign or a tree in front of the sun hides only in part
    glow = glow + torch.exp(-angle / math.radians(11.0)) * 1.3 * around
    glow = glow + torch.exp(-angle / math.radians(38.0)) * 0.30 * around
    colour = torch.tensor(SUN_COLOUR, device=image.device)
    light = (disc * 80.0 + glow)[:, None] * colour * brightness
    image = image + light.T.reshape(3, height, width)
    strength = 3.0 * visible * max(1.0 - outside / FLARE_REACH, 0.0)
    if strength == 0.0:
        return image
    return image + _flare(height, width, nearest % width, nearest // width, image.device) * strength * brightness


def _share_of_sky(is_sky: torch.Tensor, angle: torch.Tensor, reach: float) -> float:
    """Get the share of the pixels within so many degrees of the sun that show sky."""
    close = angle < math.radians(reach)
    return float((is_sky & close).sum() / close.sum().clamp(min=1))


def _flare(height: int, width: int, sun_x: int, sun_y: int, device: torch.device) -> torch.Tensor:
    """Draw ghosts, a star and a streak for a sun at a place in the image."""
    y, x = pixel_grid(height, width, device)
    scale = height / 540.0
    out = torch.zeros(3, height, width, device=device)
    for place, radius, strength, colour in GHOSTS:
        ghost_x = sun_x + place * ((width - 1) / 2.0 - sun_x)
        ghost_y = sun_y + place * ((height - 1) / 2.0 - sun_y)
        r = torch.hypot(x - ghost_x, y - ghost_y) / (radius * scale)
        ghost = 0.45 * (r < 1.0).float() * (0.5 + 0.5 * r**2) + 0.55 * torch.exp(-(((r - 0.92) / 0.10) ** 2))
        out = out + ghost * strength * torch.tensor(colour, device=device).view(3, 1, 1)
    dx, dy = x - sun_x, y - sun_y
    r, around = torch.hypot(dx, dy) / scale, torch.atan2(dy, dx)
    star = (torch.cos(3.0 * around + 0.4) ** 2) ** 40 * torch.exp(-r / 38.0) * 0.30
    star = star + (torch.cos(3.0 * around + 0.92) ** 2) ** 60 * torch.exp(-r / 22.0) * 0.15
    streak = torch.exp(-dy.abs() / (1.4 * scale)) * torch.exp(-dx.abs() / (70.0 * scale)) * 0.14
    veil = 0.05 * torch.exp(-r / 420.0)
    return out + (star + streak + veil) * torch.tensor(FLARE_COLOUR, device=device).view(3, 1, 1)
