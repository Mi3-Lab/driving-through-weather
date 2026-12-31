"""Single snowflakes near the car, drawn as the streaks that they leave during the exposure of the camera."""

import math

import numpy as np
import torch

from smokedrive.config import FRONT_CAMERA
from smokedrive.imaging import gaussian_blur
from smokedrive.weather.base import View
from smokedrive.weather.snow_conditions import SnowCondition

BOX = (16.0, 16.0, 8.0)  # metres; flakes that leave this box around the car come back in on the other side
APERTURE = 0.0019  # metres, opening of a typical dashcam lens; it blurs flakes close to the lens
NEAREST = 0.3
# Flakes are sorted by how blurred they are. A flake up to the first limit (in pixels) is drawn sharp, the next blurred.
BLUR_LIMITS, BLURS = (0.6, 1.2, 2.4, 4.8), (0.0, 0.9, 1.8, 3.5, 7.0)
DOTS_PER_STREAK, DOTS_OTHER_CAMERAS = 5, 17  # with fewer, long streaks fall apart in a camera with a narrow view


class Flakes:
    """All flakes in the box around the car."""

    def __init__(self, params: SnowCondition, wind: np.ndarray, seed: int, device: torch.device):
        """Choose place, size and speed of every flake at random."""
        self.device, self.exposure_time = device, params.exposure_time
        n = int(params.flakes * BOX[0] * BOX[1] * BOX[2])
        random = torch.Generator(device=device).manual_seed(seed * 7919 + 11)
        self.box = torch.tensor(BOX, device=device)
        self.start = torch.rand((n, 3), generator=random, device=device) * self.box
        self.size = (0.0042 * torch.exp(0.55 * torch.randn(n, generator=random, device=device))).clamp(0.0012, 0.014)
        fall = params.fall_speed * (0.7 + 0.6 * torch.rand(n, generator=random, device=device))
        turbulence = 0.12 * float(np.linalg.norm(wind)) + 0.15
        carried = torch.tensor([wind[0], wind[1], 0.0], device=device, dtype=torch.float32)
        self.velocity = carried + turbulence * torch.randn((n, 3), generator=random, device=device)
        self.velocity[:, 2] = 0.3 * turbulence * torch.randn(n, generator=random, device=device) - fall

    def draw(
        self, image: torch.Tensor, distance: torch.Tensor, view: View, car: dict, colour: torch.Tensor
    ) -> torch.Tensor:
        """Draw the flakes that are not hidden behind something into an image (3, H, W)."""
        centre = torch.tensor([car["x"], car["y"], car["z"] + 2.0], device=self.device, dtype=torch.float32)
        moved = self.start + self.velocity * view.t - centre + self.box / 2
        points = centre + torch.remainder(moved, self.box) - self.box / 2
        heading, speed = car["yaw"], car["speed"]
        ours = [speed * math.cos(heading), speed * math.sin(heading), 0.0]
        relative = self.velocity - torch.tensor(ours, device=self.device, dtype=torch.float32)
        dots = DOTS_PER_STREAK if view.camera == FRONT_CAMERA else DOTS_OTHER_CAMERAS
        height, width = distance.shape
        layers = [torch.zeros(height * width, device=self.device) for _ in BLURS]
        for k in range(dots):
            self._draw_dots(layers, points - relative * (self.exposure_time * k / (dots - 1)), dots, distance, view)
        covered = layers[0].view(1, height, width)
        for layer, blur in zip(layers[1:], BLURS[1:]):
            covered = covered + gaussian_blur(layer.view(1, height, width), blur)
        opacity = 1.0 - torch.exp(-covered)
        return image * (1 - opacity) + colour.view(3, 1, 1) * 1.35 * opacity

    def _draw_dots(self, layers: list, points: torch.Tensor, dots: int, distance: torch.Tensor, view: View):
        """Add one dot per flake to the layer that has its blur, spread over the four nearest pixels."""
        height, width = distance.shape
        column, row, far, visible = view.project(points)
        visible = visible & (far > NEAREST)
        visible = visible & (column >= 0) & (column < width - 1) & (row >= 0) & (row < height - 1)
        column, row, far, size = column[visible], row[visible], far[visible], self.size[visible]
        pixel = row.round().long().clamp(0, height - 1) * width + column.round().long().clamp(0, width - 1)
        in_front = far < distance.reshape(-1)[pixel]
        column, row, far, size = column[in_front], row[in_front], far[in_front], size[in_front]
        focal = view.focal_length
        area = ((math.pi / 4) * (size / far * focal) ** 2).clamp(min=0.35) * (1.6 / dots)
        blur = (0.42 * (size + APERTURE) / far * focal).clamp(min=0.55)
        i, j = column.floor().long(), row.floor().long()
        u, v = column - i, row - j
        corner = j * width + i
        layer = torch.bucketize(blur, torch.tensor(BLUR_LIMITS, device=self.device))
        for k in range(len(BLURS)):
            here = layer == k
            for offset, weight in (
                (0, (1 - u) * (1 - v)),
                (1, u * (1 - v)),
                (width, (1 - u) * v),
                (width + 1, u * v),
            ):
                layers[k].index_add_(0, corner[here] + offset, (area * weight)[here])
