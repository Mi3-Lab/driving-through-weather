"""Snow in the air: falling flakes and their haze, snow that blows over the ground, and the low sun after a storm.

Everything is computed in world space from the exact distance of each pixel, so all cameras see the same weather. This
is a model of appearance, not a validated simulation of particles or light.
"""

import math

import numpy as np
import torch

from smokedrive.config import FRONT_CAMERA
from smokedrive.imaging import add_lamps, clean_distance, luma_of, sky_mask, srgb_to_linear
from smokedrive.scenes.snow import SnowScene
from smokedrive.smoke.camera import Camera
from smokedrive.smoke.field import SmokeField
from smokedrive.smoke.look import SmokeLook
from smokedrive.weather.base import View, Weather
from smokedrive.weather.low_sun import add_sun
from smokedrive.weather.snow_flakes import Flakes
from smokedrive.weather.snow_on_ground import BlowingSnow, GroundPlane, RaisedSnow, cover_tops

REFERENCE_LAG = 0.12  # how fast the colours of sky and snow follow the images
DEFAULT_SKY = (0.55, 0.57, 0.60)


class SnowWeather(Weather):
    """The weather of one run on a snowy road. In the condition "clear" only the camera model is applied."""

    def __init__(self, scene: SnowScene, condition: str, seed: int = 0, device: str | torch.device = "cuda"):
        """Set up all layers."""
        super().__init__(scene, condition, seed, device)
        self.params = scene.surface
        heading = float(scene.road.centre_line(scene.scene_start + 100.0)[3])
        across, along = self.params.wind
        self.wind = across * np.array([math.sin(heading), -math.cos(heading)])
        self.wind = self.wind + along * np.array([math.cos(heading), math.sin(heading)])
        self.haze = self._make_haze() if math.isfinite(self.params.visibility) else None
        self.flakes = Flakes(self.params, self.wind, seed, self.device) if self.params.flakes else None
        self.blowing = BlowingSnow(self.params.drift, scene.family, self.wind, seed, self.device)
        self.raised = RaisedSnow(self.params.dust, self.wind, self.device)
        self.sky_colour = self.snow_colour = self.snow_brightness = None
        self.transmission = None

    def _make_haze(self) -> SmokeLook:
        """Describe the haze of the falling snow, which takes the colour of the sky."""
        field = SmokeField(
            self.visibility,
            wind=tuple(0.5 * self.wind),
            coarse_noise=0.45 + self.params.gusts,
            fine_noise=0.30,
            seed=self.seed,
            device=self.device,
        )
        haze = SmokeLook(field, device=self.device)
        haze.extinction = torch.ones(3, device=self.device)  # snow scatters all colours alike
        return haze

    def update(self, t: float, car: dict) -> float:
        """Move everything on to this moment."""
        self.car = car
        self.ground = GroundPlane(self.scene.road, car, self.device)
        self.raised.follow(t, self.scene.actors(t))
        if self.haze:
            self.haze.field.build(t, (car["x"], car["y"]), car["z"])
        return 1.0

    def visibility(self, t: float) -> float:
        """Get how far one can see through the falling snow, which changes with the gusts."""
        gust = 0.6 * math.sin(0.55 * t) + 0.4 * math.sin(1.37 * t + 1.0)
        return self.params.visibility * (1.0 + self.params.gusts * gust)

    def transmission_to(self, eye: np.ndarray, points: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Get the share of light that gets through the falling snow from each point, and how far away the point is."""
        if self.haze:
            return self.haze.field.transmission_to(eye, points, t)
        return super().transmission_to(eye, points, t)

    def make_camera(self, shape: tuple[int, int]) -> Camera:
        """Create the model of one camera, which keeps snow bright instead of grey."""
        return Camera(shape, self.seed, target=self.params.brightness, gain_range=(0.45, 3.0), device=self.device)

    # ---- image ----

    @torch.no_grad()
    def compose(self, view: View) -> torch.Tensor:
        """Add all layers to an image, and keep the share of light that comes through in `transmission` (H, W)."""
        height, width = view.distance.shape
        surface = srgb_to_linear(view.rgb, self.device)
        if self.condition == "clear":
            return surface.T.reshape(3, height, width)
        distance = clean_distance(view.distance, self.device)
        is_sky = sky_mask(distance)
        distance = torch.where(is_sky, torch.full_like(distance, 1e6), distance)
        if self.sky_colour is None or view.camera == FRONT_CAMERA:
            self._measure_colours(surface, is_sky.reshape(-1))
        lamps = surface * _lamp_mask(surface, is_sky.reshape(-1))[:, None]

        eye = torch.as_tensor(view.origin, device=self.device, dtype=torch.float32)
        rays, far = view.directions.reshape(-1, 3), distance.reshape(-1)
        out = cover_tops(surface, distance, rays, eye, self.ground, self._tint(), self.snow_brightness, self.seed)
        transmission = torch.exp(-self.blowing.optical_depth(eye, rays, far, self.ground, view.t))
        out = self._behind(out, transmission)
        depth = self.raised.optical_depth(eye, rays, far, view.t)
        if depth is not None:
            raised = torch.exp(-depth)
            out, transmission = self._behind(out, raised), transmission * raised
        if self.haze:
            self.haze.airlight = tuple(float(value) for value in self.sky_colour)
            light, share = self.haze.march_in_chunks(view.origin, rays, far, view.t)
            out, transmission = light + share * out, transmission * share[:, 1]

        through = transmission[:, None]
        thickness = 0.30 + 0.70 * (1 - through)  # lamps glow a little even where no snow is in the way
        image = add_lamps(out, lamps, through, thickness, height, width)
        if self.flakes:
            image = self.flakes.draw(image, distance, view, self.car, self.snow_colour)
        if self.params.low_sun:
            sun = torch.as_tensor(self.sun_direction, device=self.device, dtype=torch.float32)
            image = add_sun(image, rays, is_sky.reshape(-1), sun, luma_of(*self.snow_colour.unbind(-1)))
        self.transmission = transmission.reshape(height, width)
        return image

    def _behind(self, surface: torch.Tensor, transmission: torch.Tensor) -> torch.Tensor:
        """Put a layer of flying snow in front of the image."""
        return surface * transmission[:, None] + self.snow_colour * (1 - transmission[:, None])

    def _measure_colours(self, surface: torch.Tensor, is_sky: torch.Tensor):
        """Measure how bright sky and snow are in the image, and let the colours of the flying snow follow."""
        luma = luma_of(*surface.unbind(-1))
        sky = surface[is_sky].mean(0) if int(is_sky.sum()) > 2000 else self.sky_colour
        if sky is None:
            sky = torch.tensor(DEFAULT_SKY, device=self.device)
        ground = luma[~is_sky]
        snow = luma.mean()
        if ground.numel() > 1000:
            snow = torch.quantile(ground[:: max(1, ground.numel() // 200000)], 0.90)
        tint = torch.tensor(self.params.tint, device=self.device)
        flying = tint * snow if self.params.low_sun else tint * 0.90 * luma_of(*sky.unbind(-1))
        if self.sky_colour is None:
            self.sky_colour, self.snow_colour, self.snow_brightness = sky, flying, float(snow)
            return
        self.sky_colour = self.sky_colour + REFERENCE_LAG * (sky - self.sky_colour)
        self.snow_colour = self.snow_colour + REFERENCE_LAG * (flying - self.snow_colour)
        self.snow_brightness += REFERENCE_LAG * (float(snow) - self.snow_brightness)

    def _tint(self) -> torch.Tensor:
        """Get the tint of the snow that lies on cars, rails and branches."""
        if self.params.low_sun:
            return self.snow_colour / self.snow_colour.max().clamp(min=1e-3)
        return torch.tensor((0.97, 0.985, 1.0), device=self.device)


make = SnowWeather  # load_weather looks for this name


def _lamp_mask(surface: torch.Tensor, is_sky: torch.Tensor) -> torch.Tensor:
    """Tell how much each pixel is a lamp: very bright, or bright and colourful. Snow is neither."""
    most, least = surface.max(1).values, surface.min(1).values
    strength = (most - least) / most.clamp(min=1e-3)
    coloured = ((most - 0.72) / 0.2).clamp(0, 1) * ((strength - 0.45) / 0.25).clamp(0, 1)
    return (coloured + ((most - 0.955) / 0.04).clamp(0, 1)).clamp(0, 1) * (~is_sky)
