"""Rain on the road itself: rings in the water, splashes of drops, and markings that throw our headlights back."""

import torch
import torch.nn.functional as F

from smokedrive.imaging import gaussian_blur
from smokedrive.scenes.rain_road import RainRoad
from smokedrive.weather.rain_car import CarMotion, headlight_light, pixels_per_radian
from smokedrive.weather.rain_conditions import RainCondition

WHITE, YELLOW = (0.85, 0.87, 0.84), (0.95, 0.70, 0.12)
RING_CELL = 0.22  # metres; at most one ring at a time in each square of this size


class RoadPixels:
    """Which pixels of an image show the road, and where on it.

    points    what each pixel sees, in the world (H, W, 3)
    s         distance along the road of each pixel (H, W)
    lateral   offset from the centre line (H, W)
    on_road   whether the pixel shows the surface of the road, at most 160 m away (H, W)
    """

    def __init__(
        self, road: RainRoad, car: CarMotion, origin: torch.Tensor, rays: torch.Tensor, distance: torch.Tensor
    ):
        """Find the road coordinates of an image, at a quarter of its resolution."""
        device = distance.device
        height, width = distance.shape
        self.points = origin + rays * distance[..., None]
        step = 4
        x = self.points[::step, ::step, 0].reshape(-1)
        y = self.points[::step, ::step, 1].reshape(-1)
        xy = torch.as_tensor(road.xy, device=device, dtype=torch.float32)
        heading = torch.as_tensor(road.heading, device=device, dtype=torch.float32)
        first = int(max(0, min(car.s - 60.0, len(xy) - 2)))
        last = int(max(first + 2, min(car.s + 190.0, len(xy))))
        centre = xy[first:last]
        near = distance[::step, ::step].reshape(-1) < 200.0
        s, lateral = torch.zeros_like(x), torch.full_like(x, 1e3)
        if int(near.sum()) > 0:
            dx = x[near][:, None] - centre[None, :, 0]
            dy = y[near][:, None] - centre[None, :, 1]
            k = (dx * dx + dy * dy).argmin(1)
            turned = heading[first:last][k]
            dx, dy = x[near] - centre[k, 0], y[near] - centre[k, 1]
            s[near] = first + k.float() + dx * torch.cos(turned) + dy * torch.sin(turned)
            lateral[near] = -dx * torch.sin(turned) + dy * torch.cos(turned)
        small = distance[::step, ::step].shape

        def enlarge(values: torch.Tensor) -> torch.Tensor:
            """Bring values back to the size of the image."""
            values = values.reshape(1, 1, *small)
            return F.interpolate(values, size=(height, width), mode="bilinear", align_corners=False)[0, 0]

        self.s, self.lateral = enlarge(s), enlarge(lateral)
        z = torch.as_tensor(road.z, device=device, dtype=torch.float32)
        index = self.s.clamp(0, z.numel() - 1.001)
        i = index.long()
        between = index - i
        road_z = z[i] * (1 - between) + z[i + 1] * between
        self.on_road = (
            ((self.points[..., 2] - road_z).abs() < 0.09) & (distance < 160.0) & (self.lateral.abs() < road.wet_width)
        )


def light_markings(
    image: torch.Tensor,
    road: RainRoad,
    pixels: RoadPixels,
    car: CarMotion,
    condition: RainCondition,
    distance: torch.Tensor,
) -> torch.Tensor:
    """Let the painted lines shine in our headlights, because of the glass beads in them; weakly when flooded."""
    device = image.device
    dash = (torch.remainder(pixels.s, 12.0) < 3.0).float()

    def paint(lines: tuple) -> torch.Tensor:
        """Get how much each pixel shows one of some lines."""
        out = torch.zeros_like(pixels.s)
        for offset, width, dashed in lines:
            line = ((width / 2 + 0.02 - (pixels.lateral - offset).abs()) / 0.04).clamp(0, 1)
            out = torch.maximum(out, line * dash if dashed else line)
        return out

    white, yellow = (paint(lines) for lines in road.markings)
    light = headlight_light(pixels.points.reshape(-1, 3), car, condition).reshape(distance.shape)
    light = light * pixels.on_road * (distance > 4.0)
    light = (light * (0.16 if condition.night else 0.05)).clamp(max=0.9)
    colours = white[None] * torch.tensor(WHITE, device=device)[:, None, None]
    colours = colours + yellow[None] * torch.tensor(YELLOW, device=device)[:, None, None]
    return image + light[None] * colours


def add_rings(
    image: torch.Tensor,
    pixels: RoadPixels,
    condition: RainCondition,
    rays: torch.Tensor,
    distance: torch.Tensor,
    airlight: torch.Tensor,
    t: float,
) -> torch.Tensor:
    """Draw the rings that drops leave in the film of water; they can be seen close to the car only."""
    x, y = pixels.points[..., 0] / RING_CELL, pixels.points[..., 1] / RING_CELL
    column, row = torch.floor(x), torch.floor(y)
    # torch.frac keeps the sign: both numbers lie in (-1, 1), so about 7 of 8 squares get a ring, not 3 of 4
    first = torch.frac(torch.sin(column * 127.1 + row * 311.7) * 43758.5453)
    second = torch.frac(torch.sin(column * 269.5 + row * 183.3) * 24634.6345)
    rate = min(condition.rate / 25.0, 2.0) * 1.3  # rings per square and second
    age = torch.frac(float(t) * rate + first)
    there = (second < 0.75).float()
    radius = ((x - column - 0.5) ** 2 + (y - row - 0.5) ** 2).sqrt() * RING_CELL
    ring = torch.exp(-(((radius - 0.10 * age - 0.008) / 0.011) ** 2)) * (1 - age) * there
    near = pixels.on_road & (distance < 14.0)
    pixel_size = distance / pixels_per_radian(rays)
    visible = (0.02 / pixel_size.clamp(min=1e-3)).clamp(0, 1) * near
    return image * (1 + (0.55 * ring * visible)[None]) + (0.05 * ring * visible)[None] * airlight[:, None, None]


def add_splashes(
    image: torch.Tensor,
    pixels: RoadPixels,
    condition: RainCondition,
    rays: torch.Tensor,
    distance: torch.Tensor,
    airlight: torch.Tensor,
    seed: int,
) -> torch.Tensor:
    """Let drops burst on the road close to the car."""
    device = image.device
    sine = (-rays[..., 2]).clamp(min=0.03)
    ground = (distance / pixels_per_radian(rays)) ** 2 / sine  # square metres that a pixel sees
    impacts = condition.rate / 3.6e6 / 4.2e-9  # per square metre and second, for drops of 2 mm
    alive = impacts * (0.012 + condition.exposure_time)  # splashes per square metre during one exposure
    chance = (0.25 * alive * ground).clamp(max=0.2) * (pixels.on_road & (distance < 22.0))
    generator = torch.Generator(device=device).manual_seed(seed)
    hit = torch.rand(distance.shape, generator=generator, device=device) < chance
    hit = hit.float() * (2.2e-4 / ground).clamp(max=1.0)
    hit = gaussian_blur(hit[None], 0.7)[0].clamp(max=1.0)
    crown = 0.40 * airlight[:, None, None] + 0.3 * image
    return image + hit[None] * (crown - image).clamp(min=0)
