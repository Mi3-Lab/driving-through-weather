"""Weather on the desert interstate and the farm road: blowing dust, fog, a low blinding sun, and night.

The sky is drawn here for every pixel. All is computed in world space from each pixel's exact distance, so all
cameras see the same weather. In the condition "clear" there is only the sky, a little haze far away and a weak glare.
This is a model of appearance, not a validated simulation of particles or light.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

from smokedrive.imaging import KOSCHMIEDER, gaussian_blur, luma_of, pixel_grid, sky_mask, srgb_to_linear
from smokedrive.scenes.open_country import OpenScene
from smokedrive.smoke.camera import Camera
from smokedrive.smoke.noise import smoothstep
from smokedrive.weather import night
from smokedrive.weather.base import View, Weather
from smokedrive.weather.haze import Haze
from smokedrive.weather.sky import day_sky, night_sky
from smokedrive.weather.sun_glare import glare, windscreen_dirt

AIR_VISIBILITY = {"desert": 70_000.0, "valley": 22_000.0}  # metres, of the clear air far away
NIGHT_EXPOSURE, NIGHT_WHITE = 4.5, 14.0


class OpenWeather(Weather):
    """The weather of one run on the desert interstate or the farm road."""

    def __init__(self, scene: OpenScene, condition: str, seed: int = 0, device: str | torch.device = "cuda"):
        """Set up the air of the condition."""
        super().__init__(scene, condition, seed, device)
        self.air = scene.air
        self.haze = Haze(scene, seed, self.device) if self.air.medium else None
        self.sun_colour = torch.tensor(self.air.sun_colour, device=self.device)
        self.sun_up = not self.air.night and self.air.sun_height > 0
        heading = float(scene.road.centre_line(scene.scene_start)[3]) + math.radians(28.0)
        self.town = torch.tensor([math.cos(heading), math.sin(heading)], device=self.device)
        self.cameras = {}  # per camera: its number, windscreen dirt, exposure and number of images
        self.lamps = []

    def start(self, sun_direction: list[float], lamps: list[dict]):
        """Take over where the sun is, and the lamps of the world."""
        super().start(sun_direction, lamps)
        self.sun = torch.as_tensor(np.asarray(sun_direction, np.float32), device=self.device)

    def update(self, t: float, car: dict) -> float:
        """Get ready for the images of this moment and return the share of sunlight that reaches the car."""
        self.car = car
        if not self.haze:
            return 1.0
        self.haze.road_height = float(car["z"])
        if not self.sun_up:
            return 1.0
        length = min(700.0 / max(float(self.sun[2]), 0.08), 2500.0)
        r = (torch.arange(48, device=self.device) + 0.5) / 48 * length
        above_car = torch.tensor([car["x"], car["y"], car["z"] + 1.5], device=self.device, dtype=torch.float32)
        points = above_car + r[:, None] * self.sun
        return float(torch.exp(-(self.haze.extinction(points, t) * (length / 48)).sum()))

    def visibility(self, t: float) -> float:
        """Get how far one can see."""
        return self.air.visibility

    @torch.no_grad()
    def transmission_to(self, eye: np.ndarray, points: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Get the share of light that gets through the fog or dust from each point, and how far away the point is."""
        if not self.haze:
            return super().transmission_to(eye, points, t)
        eye = torch.as_tensor(np.asarray(eye, np.float32), device=self.device)
        points = torch.as_tensor(np.asarray(points, np.float32), device=self.device).reshape(-1, 3)
        distance = (points - eye).norm(dim=-1)
        return self.haze.transmission(eye, points, t).cpu().numpy(), distance.cpu().numpy()

    def make_camera(self, shape: tuple[int, int]) -> Camera:
        """Create the model of one camera. At night its exposure does not move."""
        if self.air.night:
            return night.night_camera(shape, self.seed, self.device)
        return super().make_camera(shape)

    @torch.no_grad()
    def compose(self, view: View) -> torch.Tensor:
        """Add sky, air and glare to an image."""
        height, width = view.distance.shape
        camera = self._camera(view)
        distance = torch.as_tensor(view.distance, device=self.device)
        is_sky = sky_mask(distance)
        rays = view.directions
        eye = torch.as_tensor(np.asarray(view.origin, np.float32), device=self.device)
        cos_sun = rays @ self.sun

        if self.air.night:
            image = night.linear_colours(view.rgb, self.device)
        else:
            image = srgb_to_linear(view.rgb, self.device).reshape(height, width, 3)
        brightest = image.max(-1).values
        lamps, lamp_colour = self._lamps(view, eye, distance, brightest, is_sky)
        if self.air.medium == "dust" and self.sun_up:
            image = self._dust_on_surfaces(image, eye, rays, distance, view.t)

        sky = night_sky(rays, self.town) if self.air.night else self._day_sky(rays, cos_sun)
        scene = torch.where(is_sky[..., None], sky, image)
        # the clear air far away; the sky already has its own haze towards the horizon
        far = torch.exp(-KOSCHMIEDER / AIR_VISIBILITY[self.scene.family] * distance.clamp(max=8.0e4))[..., None]
        horizon = torch.zeros(3, device=self.device)
        if not self.air.night:
            ahead = torch.tensor([[0.995, 0.0, 0.1]], device=self.device)
            horizon = self._day_sky(ahead, torch.zeros(1, device=self.device))[0]
        scene = torch.where(is_sky[..., None], scene, scene * far + horizon * (1 - far))

        passing = None
        if self.haze:
            scene, passing = self._add_haze(scene, eye, rays, distance, cos_sun, is_sky, lamps, view.t)

        lamp_brightness = 2.5 if self.air.night else 2.0
        if self.air.night:  # lamps are clipped to white in the image, so their glow takes their own colour
            source = brightest[..., None] * lamp_colour * lamps[..., None] * lamp_brightness
        else:
            source = image * lamps[..., None] * lamp_brightness
        if passing is not None:
            source = source * passing.sqrt()[..., None]
        out = scene + _bloom(source, passing)
        sunshine = self._glare(camera, rays, cos_sun, is_sky, eye, view.t)
        if sunshine is not None:
            out = out + sunshine
        out = self._expose(camera, out)
        camera["images"] += 1
        return out.clamp(min=0).permute(2, 0, 1).contiguous()

    def _camera(self, view: View) -> dict:
        """Get what is kept for one camera. Cameras are numbered in the order in which their images first arrive."""
        if view.camera not in self.cameras:
            number, shape = len(self.cameras), view.distance.shape
            height, width = shape
            y, x = pixel_grid(height, width, self.device)
            middle = torch.exp(-(((x / width - 0.5) / 0.35) ** 2 + ((y / height - 0.55) / 0.35) ** 2))
            self.cameras[view.camera] = {
                "number": number,
                "dirt": windscreen_dirt(shape, 1000 + 17 * number + self.seed, self.device),
                "middle": middle / middle.sum(),
                "exposure": None,
                "images": 0,
            }
        return self.cameras[view.camera]

    def _day_sky(self, rays: torch.Tensor, cos_sun: torch.Tensor) -> torch.Tensor:
        """Draw the sky of this condition by day."""
        return day_sky(rays, cos_sun, self.sun_colour, self.air.sun_height < 10.0, self.seed)

    def _lamps(
        self, view: View, eye: torch.Tensor, distance: torch.Tensor, brightest: torch.Tensor, is_sky: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Find the pixels that are lamps, and at night their colour.

        At night the places of all lamps are known. By day very bright pixels are lamps, except on the road nearby.
        """
        if self.air.night:
            lit = night.lit_lamps(self.lamps, self.scene.actors(view.t))
            share, colour = night.lamp_pixels(lit, eye, view.directions, distance)
            return share * ((brightest - 0.8) / 0.6).clamp(0, 1), colour
        far_or_up = (distance > 16.0) | (view.directions[..., 2] > -0.02)
        return ((brightest - 0.90) / 0.08).clamp(0, 1) * ~is_sky * far_or_up, None

    def _dust_on_surfaces(
        self, image: torch.Tensor, eye: torch.Tensor, rays: torch.Tensor, distance: torch.Tensor, t: float
    ) -> torch.Tensor:
        """Shade what lies under the dust wall and blow sand over the ground."""
        height, width = distance.shape
        image = image * self.haze.shadow(eye, rays, distance, self.sun, t)[..., None]
        cover, sand = self.haze.blowing_sand(eye, rays, distance, t)
        # the sand is lit like the ground it blows over
        luma = luma_of(image[..., 0], image[..., 1], image[..., 2])[None]
        around = gaussian_blur(F.avg_pool2d(luma, 8), 2.0)[None]
        light = (F.interpolate(around, size=(height, width), mode="bilinear")[0, 0] / 0.18).clamp(0.15, 1.0)
        return image * (1 - cover[..., None]) + sand * light[..., None] * cover[..., None]

    def _add_haze(
        self,
        scene: torch.Tensor,
        eye: torch.Tensor,
        rays: torch.Tensor,
        distance: torch.Tensor,
        cos_sun: torch.Tensor,
        is_sky: torch.Tensor,
        lamps: torch.Tensor,
        t: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Put fog or dust between the camera and the scene; also return the share of green light that passes."""
        height, width = distance.shape
        light, passing = self.haze.march(
            eye, rays.reshape(-1, 3), distance.reshape(-1), cos_sun.reshape(-1), t, self.car
        )
        light, passing = light.reshape(height, width, 3), passing.reshape(height, width)
        if self.air.night:  # repeated scattering turns most of the glow into a soft veil
            sharp = light.permute(2, 0, 1)
            soft = gaussian_blur(gaussian_blur(F.avg_pool2d(sharp[None], 8)[0], 3.0), 3.0)
            soft = F.interpolate(soft[None], size=(height, width), mode="bilinear")[0]
            light = (0.3 * sharp + 0.7 * soft).permute(1, 2, 0)
        colours = passing[..., None] ** self.haze.colour
        surfaces = colours * colours if self.air.night else colours  # light of our lamps has to go there and back
        keep = surfaces * (1 - lamps[..., None]) + colours.sqrt() * lamps[..., None]
        return light + scene * torch.where(is_sky[..., None], colours, keep), passing

    def _glare(
        self,
        camera: dict,
        rays: torch.Tensor,
        cos_sun: torch.Tensor,
        is_sky: torch.Tensor,
        eye: torch.Tensor,
        t: float,
    ) -> torch.Tensor | None:
        """Get what the sun adds inside the camera."""
        if self.air.glare <= 0 or not self.sun_up:
            return None
        through = 1.0
        if self.haze:
            through = float(self.haze.transmission(eye, (eye + self.sun * 1800.0)[None], t, 48)[0])
        height, width = cos_sun.shape
        centre = rays[height // 2, width // 2]
        yaw = self.car["yaw"]
        if float(centre[0]) * math.cos(yaw) + float(centre[1]) * math.sin(yaw) > 0.8:
            veil_share = cos_sun > 0.0  # cameras that look ahead: the windscreen is lit up to 90 degrees from the sun
        else:
            veil_share = smoothstep((cos_sun + 0.15) / 0.5)  # side cameras: a soft edge
        return glare(cos_sun, is_sky, camera["dirt"], veil_share, self.sun_colour, self.air.glare * through)

    def _expose(self, camera: dict, out: torch.Tensor) -> torch.Tensor:
        """Apply a fixed exposure at night; by day turn bright images down, with some lag."""
        # The camera model applies exposure again afterwards, and at night sensor noise again.
        if self.air.night:
            out = night.expose(out.permute(2, 0, 1), NIGHT_EXPOSURE, NIGHT_WHITE).permute(1, 2, 0)
            seed = self.seed * 7919 + camera["images"] * 13 + camera["number"] + 1
            generator = torch.Generator(device=self.device).manual_seed(seed)
            noise = torch.randn(out.shape, generator=generator, device=self.device)
            return out + torch.sqrt(0.0026 * out.clamp(min=0) + 0.0034**2) * noise
        luma = luma_of(out[..., 0], out[..., 1], out[..., 2])
        brightness = float((luma.clamp(max=1.3) * camera["middle"]).sum())
        brightest = 1.8 if self.haze else 1.0
        wanted = float(np.clip(0.42 / max(brightness, 1e-4), 0.30, brightest))
        last = camera["exposure"]
        camera["exposure"] = wanted if last is None else last + 0.35 * (wanted - last)
        return out * camera["exposure"]


make = OpenWeather  # load_weather looks for this name


def _bloom(source: torch.Tensor, passing: torch.Tensor | None) -> torch.Tensor:
    """Get the glow around lamps (H, W, 3), which is much wider in fog and dust."""
    x = source.permute(2, 0, 1)
    height, width = x.shape[-2:]

    def enlarge(small: torch.Tensor) -> torch.Tensor:
        """Bring an image back to full size."""
        return F.interpolate(small[None], size=(height, width), mode="bilinear")[0]

    glow = 0.55 * gaussian_blur(x, 2.2)
    quarter = F.avg_pool2d(x[None], 4)[0]
    glow = glow + 0.9 * enlarge(gaussian_blur(quarter, 2.6))
    wide = enlarge(gaussian_blur(F.avg_pool2d(quarter[None], 4)[0], 3.0))
    spread = 1.0 if passing is None else (1.0 + 7.0 * (1 - passing))[None]
    return (glow + 0.8 * wide * spread).permute(1, 2, 0)
