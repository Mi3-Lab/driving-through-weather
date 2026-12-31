"""A few drops of water on the front of each lens, each a small, blurred and upside-down view of the scene.

They appear at random, are pushed outwards and down by the wind of driving, and are gone after a few seconds.
"""

import math

import torch
import torch.nn.functional as F

from smokedrive.imaging import gaussian_blur, pixel_grid
from smokedrive.weather.rain_conditions import RainCondition

DROPS = 9  # on a lens that looks ahead in rain of 25 mm per hour


class LensDrops:
    """The drops on all lenses of a run."""

    def __init__(self, condition: RainCondition, device: torch.device):
        """Start with dry lenses."""
        self.condition, self.device = condition, device
        self.lenses = {}

    def draw(self, image: torch.Tensor, rays: torch.Tensor, t: float, speed: float, yaw: float) -> torch.Tensor:
        """Draw the drops of one camera into its image (3, H, W)."""
        height, width = rays.shape[:2]
        # The telephoto camera looks the same way as the wide one. Both share one set of drops by direction, so the
        # narrow camera advances that set and then draws its own.
        if float((rays[height // 2, 0] * rays[height // 2, width - 1]).sum()) > 0.5:  # less than 60 degrees across
            self._draw(image, rays, t, speed, yaw, narrow=False)
            return self._draw(image, rays, t, speed, yaw, narrow=True)
        return self._draw(image, rays, t, speed, yaw, narrow=False)

    def _draw(
        self, image: torch.Tensor, rays: torch.Tensor, t: float, speed: float, yaw: float, narrow: bool
    ) -> torch.Tensor:
        """Move the drops of one lens on to this moment and draw them."""
        _, height, width = image.shape
        forward = rays[height // 2, width // 2]
        turned = math.atan2(float(forward[1]), float(forward[0])) - yaw
        direction = int(round(math.degrees(math.atan2(math.sin(turned), math.cos(turned))) / 15.0))
        key = ("narrow", height, width) if narrow else (height, width, direction)
        lens = self.lenses.get(key)
        if lens is None:  # the seed of the run plays no part: every --seed has the same drops on the lenses
            generator = torch.Generator(device="cpu").manual_seed(4000 + 17 * key[2] + height)
            lens = self.lenses[key] = {"generator": generator, "drops": [], "t": float(t)}
        step = max(0.0, min(float(t) - lens["t"], 0.5))
        lens["t"] = float(t)
        ahead = max(0.0, math.cos(turned))  # cameras that look sideways or back collect far fewer drops
        wanted = DROPS * (0.25 + 0.75 * ahead) * min(self.condition.rate / 25.0, 1.6)
        self._move(lens, step, speed, wanted, width)
        if not lens["drops"]:
            return image
        return self._paint(image, lens["drops"])

    def _move(self, lens: dict, step: float, speed: float, wanted: float, width: int):
        """Let the drops of a lens age and run outwards, take away old ones and add new ones."""
        generator = lens["generator"]
        for drop in lens["drops"]:
            drop["age"] += step
            pull = (0.004 + 0.0018 * speed) * step * (0.5 + drop["r"] / 30.0)
            drop["u"] += (drop["u"] - 0.5) * pull * 6.0
            drop["v"] += pull * 2.2 + (drop["v"] - 0.5) * pull * 3.0
        lens["drops"] = [d for d in lens["drops"] if d["age"] < d["life"] and -0.05 < d["u"] < 1.05 and d["v"] < 1.05]
        while len(lens["drops"]) < wanted and (
            len(lens["drops"]) < 2 or float(torch.rand(1, generator=generator)) < 0.25
        ):
            u, v, r, life = (float(x) for x in torch.rand(4, generator=generator))
            radius = (7.0 + 30.0 * r**2.2) * width / 1920.0
            lens["drops"].append({"u": u, "v": 0.05 + 0.9 * v, "r": radius, "life": 2.5 + 7.0 * life, "age": 0.0})

    def _paint(self, image: torch.Tensor, drops: list) -> torch.Tensor:
        """Draw drops into an image (3, H, W)."""
        device = self.device
        _, height, width = image.shape
        small = F.interpolate(image[None], scale_factor=0.125, mode="bilinear", align_corners=False)
        small = gaussian_blur(small[0], 1.2)[None]
        rows, columns = pixel_grid(height, width, device)
        out = image
        for drop in drops:
            cx, cy, r = drop["u"] * width, drop["v"] * height, drop["r"]
            x0, x1 = int(max(0, cx - 2 * r)), int(min(width, cx + 2 * r + 1))
            y0, y1 = int(max(0, cy - 2 * r)), int(min(height, cy + 2 * r + 1))
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            dx, dy = columns[y0:y1, x0:x1] - cx, (rows[y0:y1, x0:x1] - cy) * 0.88
            rho = (dx * dx + dy * dy).sqrt() / r
            fade = min(1.0, drop["age"] / 0.3) * min(1.0, (drop["life"] - drop["age"]) / 0.6)
            alpha = ((1.15 - rho) / 0.55).clamp(0, 1) ** 1.5 * 0.82 * fade  # a soft edge, far out of focus
            source_x = cx - dx * 3.2  # the view through a drop is wide and upside down
            source_y = cy - dy * 3.2 - 0.6 * r
            grid = torch.stack([(source_x + 0.5) / width * 2 - 1, (source_y + 0.5) / height * 2 - 1], -1)[None]
            seen = F.grid_sample(small, grid, mode="bilinear", padding_mode="border", align_corners=False)[0]
            rim = 1 - 0.25 * torch.exp(-(((rho - 0.95) / 0.18) ** 2))
            patch = out[:, y0:y1, x0:x1]
            out = out.clone() if out is image else out
            out[:, y0:y1, x0:x1] = patch * (1 - alpha[None]) + alpha[None] * seen * 0.92 * rim[None]
        return out
