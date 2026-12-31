"""Rain in the camera images: everything that the simulator cannot draw.

The rendered image already has the wet road with its reflections, the overcast or night light and all lamps. On top
of that come, per camera and from the exact distance of every pixel: motion blur, our headlights in the road markings,
rings and splashes on the road, spray behind the vehicles, haze, glare around lamps, rain streaks and drops on the lens.
Physical parameters drive a model of appearance, not a validated radiative-transfer simulation.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

from smokedrive.imaging import KOSCHMIEDER, SKY_DISTANCE, clean_distance, gaussian_blur, pixel_grid, srgb_to_linear
from smokedrive.scenes.rain import RainScene
from smokedrive.smoke.camera import Camera
from smokedrive.weather.base import View, Weather
from smokedrive.weather.night import expose, lamp_pixels, linear_colours, lit_lamps, night_camera
from smokedrive.weather.rain_car import CarMotion
from smokedrive.weather.rain_drops import Drops
from smokedrive.weather.rain_lens import LensDrops
from smokedrive.weather.rain_on_road import RoadPixels, add_rings, add_splashes, light_markings
from smokedrive.weather.rain_spray import spray_puffs, spray_transmission

NIGHT_EXPOSURE, NIGHT_WHITE = 1.8, 9.0
BLUR_TAPS = 17


class RainWeather(Weather):
    """The weather of one run on a rain road. In the condition "clear" only the camera model is applied."""

    def __init__(self, scene: RainScene, condition: str, seed: int = 0, device: str | torch.device = "cuda"):
        """Set up all layers."""
        super().__init__(scene, condition, seed, device)
        self.params = scene.weather_condition
        self.extinction = KOSCHMIEDER / self.params.visibility  # per metre
        self.car = CarMotion(scene.road)
        self.drops = Drops(self.params, seed, self.device) if self.params.wet else None
        self.lens = LensDrops(self.params, self.device)
        self.sky_colour = self.sky_share = None  # running estimates over all images
        self.transmission = None

    def update(self, t: float, car: dict) -> float:
        """Follow the car to this moment."""
        self.car.follow(float(t), (float(car["x"]), float(car["y"]), float(car["z"])))
        return 1.0

    def visibility(self, t: float) -> float:
        """Get how far one can see through rain and spray."""
        return self.params.visibility if self.params.wet else math.inf

    def transmission_to(self, eye: np.ndarray, points: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Get the share of light that gets through the rain from each point, and how far away the point is."""
        share, distance = super().transmission_to(eye, points, t)
        if self.params.wet:
            share = np.exp(-self.extinction * distance)
        return share, distance

    def make_camera(self, shape: tuple[int, int]) -> Camera:
        """Create the model of one camera; at night its exposure is fixed."""
        if self.params.night:
            return night_camera(shape, self.seed, self.device)
        return super().make_camera(shape)

    # ---- image ----

    @torch.no_grad()
    def compose(self, view: View) -> torch.Tensor:
        """Add all layers to an image after `update` and keep the share of light that gets through in `transmission`."""
        height, width = view.distance.shape
        if not self.params.wet:
            return srgb_to_linear(view.rgb, self.device).T.reshape(3, height, width)
        distance = clean_distance(view.distance, self.device)
        sky = distance >= SKY_DISTANCE
        distance = torch.where(sky, torch.full_like(distance, 1e6), distance)
        rays = view.directions.to(self.device).float()
        origin = torch.as_tensor(np.asarray(view.origin, np.float32), device=self.device)
        lamps = lamp_colour = None
        if self.params.night:
            linear = linear_colours(view.rgb, self.device)
            lit = lit_lamps(self.lamps, self.scene.actors(view.t))
            lamps, lamp_colour = lamp_pixels(lit, origin, rays, distance)
        else:
            linear = srgb_to_linear(view.rgb, self.device).reshape(height, width, 3)
        airlight = self._airlight(linear, rays, sky)
        image = linear.permute(2, 0, 1)
        if self.car.speed > 1.0:
            image = self._motion_blur(image, rays, distance)

        pixels = RoadPixels(self.scene.road, self.car, origin, rays, distance)
        if self.params.dim and self.params.our_headlights > 0:
            image = light_markings(image, self.scene.road, pixels, self.car, self.params, distance)
        image = add_rings(image, pixels, self.params, rays, distance, airlight, view.t)
        # the seed of the run plays no part in the splashes
        seed = 77 * self.car.frame + int(abs(float(origin[0] + origin[1])) * 13) % 9973
        image = add_splashes(image, pixels, self.params, rays, distance, airlight, seed)

        transmission = torch.exp(-self.extinction * distance)
        puffs = spray_puffs(self.scene, view.t, self.car, self.params.spray)
        if puffs:
            through = spray_transmission(puffs, origin, rays, distance)
            colour = (1.05 if not self.params.dim else 0.75) * airlight[:, None, None]
            image = image * through[None] + (1 - through[None]) * colour

        image = self._haze_and_glare(image, distance, sky, transmission, lamps, lamp_colour, airlight)
        image = self.drops.draw(image, view, distance, rays, origin, self.car, airlight)
        image = self.lens.draw(image, rays, view.t, self.car.speed, self.car.yaw)
        if puffs:
            transmission = transmission * through
        self.transmission = transmission.clamp(0, 1)
        if self.params.night:
            image = expose(image, NIGHT_EXPOSURE, NIGHT_WHITE)
        return image.clamp(min=0)

    def _airlight(self, linear: torch.Tensor, rays: torch.Tensor, sky: torch.Tensor) -> torch.Tensor:
        """Estimate the colour of the light that rain and mist scatter towards the camera, from the sky it sees."""
        horizon = sky & (rays[..., 2] > 0.02) & (rays[..., 2] < 0.30)
        if int(horizon.sum()) > 2000:
            now = linear[horizon].median(0).values
        elif self.sky_colour is None:
            now = linear.reshape(-1, 3).mean(0) * 1.8
        else:
            now = self.sky_colour
        self.sky_colour = now if self.sky_colour is None else 0.9 * self.sky_colour + 0.1 * now
        # under trees and between buildings less of the sky's light reaches the air
        up = rays[..., 2] > 0.05
        share = float((sky & up).sum()) / max(float(up.sum()), 1.0)
        self.sky_share = share if self.sky_share is None else 0.9 * self.sky_share + 0.1 * share
        return (self.sky_colour * (0.15 + 0.85 * min(1.0, self.sky_share / 0.6))).clamp(min=1e-4)

    def _motion_blur(self, image: torch.Tensor, rays: torch.Tensor, distance: torch.Tensor) -> torch.Tensor:
        """Smear the image as our own movement does during one exposure."""
        device = self.device
        height, width = distance.shape
        velocity = torch.as_tensor(self.car.velocity.astype(np.float32), device=device)
        moved = velocity * self.params.exposure_time
        longest = 10.0 if self.params.dim else 16.0  # pixels; long smears of lamps look like faults
        change = -(moved[None, None, :] - (rays @ moved)[..., None] * rays) / distance[..., None]  # of each ray
        by_column, by_row = torch.zeros_like(rays), torch.zeros_like(rays)
        by_column[:, 1:-1] = (rays[:, 2:] - rays[:, :-2]) / 2
        by_row[1:-1] = (rays[2:] - rays[:-2]) / 2
        by_column[:, 0], by_column[:, -1] = by_column[:, 1], by_column[:, -2]
        by_row[0], by_row[-1] = by_row[1], by_row[-2]
        # how many columns and rows that change is
        a11, a12, a22 = (by_column**2).sum(-1), (by_column * by_row).sum(-1), (by_row**2).sum(-1)
        b1, b2 = (by_column * change).sum(-1), (by_row * change).sum(-1)
        determinant = (a11 * a22 - a12 * a12).clamp(min=1e-18)
        across = ((a22 * b1 - a12 * b2) / determinant).clamp(-longest, longest)
        down = ((a11 * b2 - a12 * b1) / determinant).clamp(-longest, longest)
        if float(torch.maximum(across.abs(), down.abs()).max()) <= 0.7:
            return image
        rows, columns = pixel_grid(height, width, device)
        total = torch.zeros_like(image)
        for k in range(BLUR_TAPS):
            f = k / (BLUR_TAPS - 1) - 0.5
            grid_x = (columns + across * f + 0.5) / width * 2 - 1
            grid_y = (rows + down * f + 0.5) / height * 2 - 1
            grid = torch.stack([grid_x, grid_y], -1)[None]
            total += F.grid_sample(image[None], grid, mode="bilinear", padding_mode="border", align_corners=False)[0]
        return total / BLUR_TAPS

    def _haze_and_glare(
        self,
        image: torch.Tensor,
        distance: torch.Tensor,
        sky: torch.Tensor,
        transmission: torch.Tensor,
        lamps: torch.Tensor | None,
        lamp_colour: torch.Tensor | None,
        airlight: torch.Tensor,
    ) -> torch.Tensor:
        """Fade everything into the haze; lamps shine further and glow in it, most when it is dark."""
        params = self.params
        through = torch.where(sky, torch.full_like(transmission, 0.55), transmission)  # the sky keeps its clouds
        out = image * through[None] + (1 - through[None]) * airlight[:, None, None]
        if not params.dim:
            return out
        brightest = image.max(0).values
        if lamps is None:
            share = ((brightest - 0.55) / 0.35).clamp(0, 1) * (~sky)
            glowing = image * share[None]
        else:  # at night only real lamps glare, and take their own colour, as the image is white where they are
            share = ((brightest - 0.8) / 0.6).clamp(0, 1) * lamps
            glowing = brightest[None] * lamp_colour.permute(2, 0, 1) * share[None]
        out = out + glowing * (transmission.sqrt() - transmission)[None]
        thickness = (1 - torch.exp(-3.0 * self.extinction * distance.clamp(max=400.0)))[None]
        source = glowing * transmission.sqrt()[None]
        bloom = gaussian_blur(source, 3.0) * 1.2 + gaussian_blur(source, 11.0) * 3.0
        return out + (1.0 if params.night else 0.3) * bloom * (0.25 + 0.75 * thickness)


make = RainWeather  # load_weather looks for this name
