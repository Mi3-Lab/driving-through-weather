"""What the smoke and the weather share: the distances and colours of camera images, and the law of haze."""

from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F

KOSCHMIEDER = 3.912  # -ln(0.02): extinction in 1/m is KOSCHMIEDER / visibility in m
LUMA = (0.2126, 0.7152, 0.0722)  # share of red, green and blue in the brightness (Rec. 709)
SKY_DISTANCE = 5.0e4  # pixels rendered at or beyond this distance are sky


def clean_distance(distance: np.ndarray, device: torch.device) -> torch.Tensor:
    """Turn a distance image into a tensor, with missing values set to very far."""
    distance = torch.as_tensor(np.asarray(distance, np.float32), device=device)
    return torch.where(torch.isfinite(distance) & (distance > 0), distance, torch.full_like(distance, 1e6))


def srgb_to_linear(rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert an 8-bit image to linear colours, one row per pixel."""
    return (torch.as_tensor(np.asarray(rgb), device=device).float() / 255.0).reshape(-1, 3) ** 2.2


def gaussian_blur(image: torch.Tensor, sigma: float) -> torch.Tensor:
    """Blur an image (channels, H, W)."""
    radius = max(1, int(3 * sigma))
    x = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
    kernel = torch.exp(-x * x / (2 * sigma * sigma))
    kernel = kernel / kernel.sum()
    channels = image.shape[0]
    out = F.conv2d(
        image[None], kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1), padding=(0, radius), groups=channels
    )
    return F.conv2d(out, kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1), padding=(radius, 0), groups=channels)[0]


def luma_of(red: torch.Tensor, green: torch.Tensor, blue: torch.Tensor) -> torch.Tensor:
    """Get the brightness of colours from their red, green and blue parts."""
    return LUMA[0] * red + LUMA[1] * green + LUMA[2] * blue


def sky_mask(distance: torch.Tensor) -> torch.Tensor:
    """Tell which pixels (H, W) are sky or touch it, where leaf edges still have the colour of the sky."""
    return F.max_pool2d((distance >= SKY_DISTANCE).float()[None, None], 3, 1, 1)[0, 0] > 0


def transmission_along(
    extinction: Callable[[torch.Tensor], torch.Tensor], eye: torch.Tensor, points: torch.Tensor, steps: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Get the share of light that reaches the eye from each point (n, 3), and how far away each point is."""
    towards = points - eye
    distance = towards.norm(dim=-1)
    share = (torch.arange(steps, device=points.device) + 0.5) / steps
    samples = eye + towards[:, None, :] * share[None, :, None]
    return torch.exp(-(extinction(samples) * (distance[:, None] / steps)).sum(1)), distance


def pixel_grid(height: int, width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Get two images (H, W) with the row and the column of every pixel."""
    rows = torch.arange(height, device=device, dtype=torch.float32)
    columns = torch.arange(width, device=device, dtype=torch.float32)
    return torch.meshgrid(rows, columns, indexing="ij")


def add_lamps(
    out: torch.Tensor, lamp: torch.Tensor, green: torch.Tensor, thickness: torch.Tensor, height: int, width: int
) -> torch.Tensor:
    """Let lamps shine further through the air than other surfaces and glow in it, giving an image (3, H, W).

    out          colours of the image seen through the air, one row per pixel (n, 3)
    lamp         colours of the lamps, black where there is none (n, 3)
    green        share of green light that gets through (n, 1)
    thickness    how strong the glow is at each pixel (n, 1)
    """
    out = out + lamp * (green.sqrt() - green)
    image = out.T.reshape(3, height, width)
    source = (lamp * green.sqrt()).T.reshape(3, height, width)
    glow = gaussian_blur(source, 3.0) * 1.5 + gaussian_blur(source, 12.0) * 4.0
    return image + glow * thickness.T.reshape(1, height, width)
