"""Rain streaks: drops that fall through the world, each drawn as the stretch it covers during one exposure.

Only drops big enough to be seen are followed; the many small ones are part of the haze. A drop covers very little of a
streak, so streaks are faint; they are hidden behind anything that is nearer, and at night they shine in our headlights.
"""

import math

import torch

from smokedrive.imaging import gaussian_blur
from smokedrive.weather.base import View
from smokedrive.weather.rain_car import CarMotion, headlight_light, pixels_per_radian
from smokedrive.weather.rain_conditions import RainCondition

BOX = (20.0, 20.0, 10.0)  # the drops repeat in boxes of this size around the camera, in metres
MOST_DROPS = 600000
SAMPLES = 56  # points along a streak
BLUR = (5.0, 1.8, 0.8)  # of near, middle and far streaks, which are more or less out of focus


class Drops:
    """The drops of one run. Sizes follow Marshall and Palmer, fall speeds the size."""

    def __init__(self, condition: RainCondition, seed: int, device: torch.device):
        """Scatter the drops."""
        self.condition, self.device = condition, device
        generator = torch.Generator(device="cpu").manual_seed(1000 + seed)
        self.box = torch.tensor(BOX, device=device)
        slope = 4.1 * condition.rate**-0.21  # of the number of drops over their size, per mm
        volume = float(self.box.prod())
        smallest = max(0.8, -math.log(MOST_DROPS * slope / (8000.0 * volume)) / slope)
        n = int(8000.0 / slope * math.exp(-slope * smallest) * volume)
        self.start = (torch.rand(n, 3, generator=generator) * self.box.cpu()).to(device)
        sizes = torch.empty(n).exponential_(slope, generator=generator)
        self.size = (smallest + sizes).clamp(max=6.0).to(device) * 1e-3  # metres
        fall = 9.65 - 10.3 * torch.exp(-0.6 * self.size * 1e3)
        wind = torch.tensor(condition.wind, dtype=torch.float32)
        gusts = 0.6 * torch.randn(n, 2, generator=generator)
        self.velocity = torch.cat([(wind[None] + gusts).to(device), -fall[:, None]], 1)

    def draw(
        self,
        image: torch.Tensor,
        view: View,
        distance: torch.Tensor,
        rays: torch.Tensor,
        origin: torch.Tensor,
        car: CarMotion,
        airlight: torch.Tensor,
    ) -> torch.Tensor:
        """Draw the streaks into an image in linear colours (3, H, W)."""
        found = self._around(view.t, rays, origin, car)
        if found is None:
            return image
        middle, relative, size, far, p = found
        ends, seen = self._streaks(view, distance, rays, origin, middle, relative, far)
        if int(seen.sum()) == 0:
            return image
        ends, size, far, p = [e[seen] for e in ends], size[seen], far[seen], p[seen]
        across = pixels_per_radian(rays) * size / far  # of the drop in pixels
        mass = (math.pi / 4) * across * across * (1.0 if self.condition.dim else 1.7)  # pixels covered by the drop
        # farther than 3 m drops are smaller than a pixel and part of the haze; a little stays and fades out
        mass = mass * torch.where(far > 3.0, 0.30 * ((10.0 - far) / 7.0).clamp(0, 1), torch.ones_like(far))
        beam = headlight_light(p, car, self.condition) if self.condition.dim else None
        covered, lit = self._collect(distance.shape, ends, mass, far, beam)
        alpha, glow = self._focus(covered, lit)
        brightness = 1.25 * airlight[:, None, None]
        out = image * (1 - alpha[None]) + alpha[None] * torch.maximum(brightness, image * 0.9)
        if lit is not None:  # drops in the beams throw headlight back and stand out against the dark
            colour = torch.tensor([1.0, 0.97, 0.90], device=self.device)[:, None, None]
            out = out + (0.08 if self.condition.night else 0.03) * glow.clamp(max=3.0)[None] * colour
        return out

    def _around(self, t: float, rays: torch.Tensor, origin: torch.Tensor, car: CarMotion) -> tuple | None:
        """Find the drops close in front of a camera: offset, speed past the car, size, distance and place."""
        height, width = rays.shape[:2]
        p = torch.remainder(self.start + self.velocity * float(t), self.box)
        p = origin + torch.remainder(p - origin + self.box / 2, self.box) - self.box / 2  # nearest copy to the camera
        relative = self.velocity - torch.as_tensor(car.velocity, device=self.device, dtype=torch.float32)[None]
        middle = p - origin
        far = middle.norm(dim=1)
        keep = (far > 0.35) & (far < 10.0) & ((middle @ rays[height // 2, width // 2]) > 0.15)
        if int(keep.sum()) == 0:
            return None
        return middle[keep], relative[keep], self.size[keep], far[keep], p[keep]

    def _streaks(
        self,
        view: View,
        distance: torch.Tensor,
        rays: torch.Tensor,
        origin: torch.Tensor,
        middle: torch.Tensor,
        relative: torch.Tensor,
        far: torch.Tensor,
    ) -> tuple:
        """Find where the streak of each drop begins and ends in the image, and which of them can be seen."""
        height, width = distance.shape
        exposure = min(max(self.condition.exposure_time, 1 / 120), 1 / 80)
        forward = rays[height // 2, width // 2]

        def onto_image(offset: torch.Tensor) -> tuple:
            """Find the pixel of points given relative to the camera."""
            column, row, away, visible = view.project(origin + offset)
            ahead = (offset @ forward) / away > 0.05
            inside = (column > -40) & (column < width + 40) & (row > -40) & (row < height + 40)
            return column, row, visible & ahead & inside

        u0, v0, ok0 = onto_image(middle - relative * (exposure / 2))
        u1, v1, ok1 = onto_image(middle + relative * (exposure / 2))
        um, vm = (u0 + u1) / 2, (v0 + v1) / 2
        ok = ok0 & ok1 & (um > 0) & (um < width - 1) & (vm > 0) & (vm < height - 1)
        ok &= distance[vm.clamp(0, height - 1).long(), um.clamp(0, width - 1).long()] > far  # hidden behind the scene
        return (u0, v0, u1, v1), ok

    def _collect(
        self, shape: tuple, ends: list, mass: torch.Tensor, far: torch.Tensor, beam: torch.Tensor | None
    ) -> tuple:
        """Add up what the streaks cover of near, middle and far pixels, and how much of that our headlights light."""
        height, width = shape
        u0, v0, u1, v1 = ends
        covered = torch.zeros(3, height * width, device=self.device)  # near, middle and far
        lit = torch.zeros(3, height * width, device=self.device) if beam is not None else None
        layer = torch.where(far < 1.2, 0, torch.where(far < 3.0, 1, 2))
        along = (torch.arange(SAMPLES, device=self.device, dtype=torch.float32) + 0.5) / SAMPLES
        columns = u0[:, None] + (u1 - u0)[:, None] * along[None]
        rows = v0[:, None] + (v1 - v0)[:, None] * along[None]
        inside = (columns >= 0) & (columns < width - 1) & (rows >= 0) & (rows < height - 1)
        pixel = rows.clamp(0, height - 1).round().long() * width + columns.clamp(0, width - 1).round().long()
        weight = (mass / SAMPLES)[:, None].expand(-1, SAMPLES) * inside
        for k in range(3):
            chosen = layer == k
            if int(chosen.sum()) == 0:
                continue
            covered[k].index_put_((pixel[chosen].reshape(-1),), weight[chosen].reshape(-1), accumulate=True)
            if lit is not None:
                shine = (weight[chosen] * beam[chosen][:, None]).reshape(-1)
                lit[k].index_put_((pixel[chosen].reshape(-1),), shine, accumulate=True)
        return covered.reshape(3, height, width), None if lit is None else lit.reshape(3, height, width)

    def _focus(self, covered: torch.Tensor, lit: torch.Tensor | None) -> tuple:
        """Blur near, middle and far streaks each in its own way and put them together."""
        alpha = torch.zeros(covered.shape[1:], device=self.device)
        glow = torch.zeros(covered.shape[1:], device=self.device)
        for k in range(3):
            alpha = alpha + gaussian_blur(covered[k][None], BLUR[k])[0]
            if lit is not None:
                glow = glow + gaussian_blur(lit[k][None], BLUR[k])[0]
        return alpha.clamp(0, 0.9), glow
