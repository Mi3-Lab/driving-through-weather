"""Fog and blowing dust: how dense they are at every place, the light they scatter into the camera and their shadows.

Fog lies low and patchy over the whole farm road. Dust is a wall of 300 m or more that crosses the desert interstate and
moves towards our car. Light is followed along every pixel ray; at night that includes our own low beams.
"""

import math

import torch
import torch.nn.functional as F

from smokedrive.imaging import KOSCHMIEDER, gaussian_blur, transmission_along
from smokedrive.scenes.open_country import OpenScene
from smokedrive.smoke.noise import smoothstep
from smokedrive.weather.air_noise import value_noise_2d
from smokedrive.weather.night_light import HEADLIGHTS, low_beam

DUST_FRONT = 190.0  # metres past the start of the scene where the dust wall is when the clock is 0
DUST_SPEED = 12.0  # m/s, towards our car
DUST_EXTINCTION = (0.86, 1.0, 1.32)  # dust takes more blue than red light
STEPS = 24  # along every pixel ray
CHUNK = 1 << 17  # rays at a time
BACKSCATTER = 170 * 110.0 * 4.4 / 600.0  # brightness of our low beams seen in fog
NIGHT_VEIL = 0.25  # at the full brightness their glow hides the road from the narrow front camera
DAY_VEIL = 0.004  # next to daylight the beams barely show


class Haze:
    """The medium of one scene, "fog" or "dust"."""

    def __init__(self, scene: OpenScene, seed: int, device: torch.device):
        """Set up the medium."""
        self.scene, self.seed, self.device = scene, seed, device
        self.kind, self.night = scene.air.medium, scene.air.night
        self.density = KOSCHMIEDER / scene.air.visibility  # extinction per metre
        x, y, z, heading = (float(value) for value in scene.road.centre_line(scene.scene_start))
        self.origin = torch.tensor([x, y], device=device)
        self.along = torch.tensor([math.cos(heading), math.sin(heading)], device=device)
        self.left = torch.tensor([-math.sin(heading), math.cos(heading)], device=device)
        self.wall_height = z
        self.road_height = 0.0
        colour = DUST_EXTINCTION if self.kind == "dust" else (1.0, 1.0, 1.0)
        self.colour = torch.tensor(colour, device=device)

    def _inside_dust(self, points: torch.Tensor, t: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get how deep behind the billowing front of the dust wall points are, their offset and their height."""
        relative = points[..., :2] - self.origin
        a = relative @ self.along - (DUST_FRONT - DUST_SPEED * self.scene.clock(t))
        b = relative @ self.left
        height = points[..., 2] - self.wall_height
        seed = self.seed
        billows = 70.0 * (value_noise_2d(b / 130.0, height / 95.0 + 0.04 * t, seed + 3) - 0.5)
        billows = billows + 26.0 * (value_noise_2d(b / 37.0, height / 31.0 - 0.07 * t, seed + 4) - 0.5)
        billows = billows + 9.0 * (value_noise_2d(b / 11.0, height / 8.0 - 0.21 * t, seed + 13) - 0.5)
        billows = billows + 3.5 * (value_noise_2d(b / 3.7, height / 3.1 - 0.4 * t, seed + 14) - 0.5)
        return a + billows + 0.10 * height.clamp(min=0), b, height  # the front leans forward with height

    def extinction(self, points: torch.Tensor, t: float) -> torch.Tensor:
        """Get the extinction per metre of green light at world points (..., 3)."""
        if self.kind == "fog":
            return self._fog(points, t)
        deep, b, height = self._inside_dust(points, t)
        seed = self.seed
        top = 330.0 + 160.0 * value_noise_2d(b / 420.0, deep / 500.0, seed + 5)
        coarse = value_noise_2d(points[..., 0] / 60.0, points[..., 1] / 60.0 + 0.05 * t, seed + 6)
        fine = value_noise_2d(points[..., 0] / 14.0 + 0.3 * t, points[..., 1] / 14.0 + points[..., 2] / 9.0, seed + 16)
        share = 0.50 + 0.56 * coarse + 0.44 * fine
        return self.density * smoothstep(deep / 75.0) * smoothstep((top - height) / 70.0) * share

    def _fog(self, points: torch.Tensor, t: float) -> torch.Tensor:
        """Get the extinction of the fog."""
        x, y, height = points[..., 0], points[..., 1], points[..., 2] - self.road_height
        seed = self.seed
        a = value_noise_2d(x / 150.0 + 0.012 * t, y / 150.0, seed + 1)
        b = value_noise_2d(x / 37.0 - 0.03 * t, y / 37.0, seed + 2)
        c = value_noise_2d(x / 520.0 + 0.006 * t, y / 520.0 + 3.3, seed + 15)
        patches = (0.30 + 0.75 * a + 0.30 * b + 0.55 * c).clamp(0.38, 1.75)
        if self.night:  # wisps a few metres across that drift through the beams
            z = points[..., 2]
            d = value_noise_2d(x / 9.0 + 0.35 * t, y / 9.0 + z / 5.0, seed + 31)
            e = value_noise_2d(x / 3.1 - 0.5 * t, y / 3.1 + z / 2.3, seed + 32)
            patches = patches * (0.62 + 0.52 * d + 0.24 * e)
        top = 34.0 + 22.0 * a
        return self.density * patches * torch.exp(-((height - top).clamp(min=0)) / 14.0)

    def transmission(self, eye: torch.Tensor, points: torch.Tensor, t: float, steps: int = 64) -> torch.Tensor:
        """Get the share of green light that reaches the eye from each point."""
        return transmission_along(lambda samples: self.extinction(samples, t), eye, points, steps)[0]

    def _airlight(self, points: torch.Tensor, cos_sun: torch.Tensor, t: float, low_sun: bool) -> torch.Tensor:
        """Get the light that sun and sky send towards the camera from points (rays, steps, 3)."""
        if self.night:
            return torch.tensor((0.0030, 0.0032, 0.0040), device=self.device).expand(*points.shape[:-1], 3)
        angle = torch.acos(cos_sun.clamp(-1, 1))[:, None]
        if self.kind == "fog":
            forward = 1.0 + 0.55 * torch.exp(-angle / math.radians(28.0))
            above = 1.0 + 0.10 * ((points[..., 2] - self.road_height) / 30.0).clamp(0, 1)
            return (forward * above)[..., None] * torch.tensor((0.60, 0.62, 0.64), device=self.device)
        deep, b, height = self._inside_dust(points, t)
        lobes = value_noise_2d(b / 75.0 + 0.03 * t, height / 60.0 + deep / 110.0, self.seed + 7)
        light = (
            (0.22 + 0.78 * torch.exp(-deep.clamp(min=0) / 170.0))
            * (0.70 + 0.55 * lobes)
            * (0.75 + 0.25 * (height / 250.0).clamp(0, 1))
        )
        forward = 1.0 + 0.6 * torch.exp(-angle / math.radians(22.0))
        tan = torch.tensor((0.56, 0.41, 0.25), device=self.device) * (0.75 if low_sun else 1.0)
        dark = torch.tensor((0.50, 0.30, 0.13), device=self.device)
        k = torch.exp(-deep.clamp(min=0) / 220.0)[..., None]
        return (light * forward)[..., None] * (tan * k + dark * (1 - k))

    def _low_beams(self, points: torch.Tensor, rays: torch.Tensor, extinction: torch.Tensor, car: dict) -> torch.Tensor:
        """Get the light of our own low beams that points (rays, steps, 3) send back towards the camera."""
        cos, sin = math.cos(car["yaw"]), math.sin(car["yaw"])
        total = 0.0
        for x, y, z in HEADLIGHTS:
            lamp = torch.tensor(
                [car["x"] + cos * x - sin * y, car["y"] + sin * x + cos * y, car["z"] + z], device=self.device
            )
            v = points - lamp
            squared = (v * v).sum(-1) + 0.2
            r = squared.sqrt()
            ahead = v[..., 0] * cos + v[..., 1] * sin
            aside = -v[..., 0] * sin + v[..., 1] * cos
            yaw = torch.atan2(aside, ahead.clamp(min=1e-3))
            pitch = torch.asin((v[..., 2] / r).clamp(-1, 1))
            hood = ((r - 1.5) / 2.0).clamp(0, 1)  # the bonnet hides the first metres
            beam = low_beam(yaw, pitch, torch) * (ahead > 0.3) * hood
            cos_angle = -((v / r[..., None]) * rays[:, None, :]).sum(-1)
            phase = 0.85 * _phase(0.80, cos_angle) + 0.15 * _phase(-0.35, cos_angle)
            total = total + beam / squared * torch.exp(-extinction * r) * phase * (4 * math.pi)
        return (BACKSCATTER * total)[..., None] * torch.tensor((1.0, 0.96, 0.88), device=self.device)

    def march(
        self, eye: torch.Tensor, rays: torch.Tensor, distance: torch.Tensor, cos_sun: torch.Tensor, t: float, car: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Follow pixel rays (n, 3) and get the scattered light (n, 3) and the share of green light that passes (n)."""
        farthest = 1700.0 if self.kind == "dust" else 420.0
        u = (torch.arange(STEPS, device=self.device) + 0.5) / STEPS
        first, last = (u - 0.5 / STEPS) ** 2, (u + 0.5 / STEPS) ** 2  # short steps near the camera
        low_sun = self.scene.air.sun_height < 10.0
        scattered, passing = [], []
        for k in range(0, rays.shape[0], CHUNK):
            ray, length = rays[k : k + CHUNK], distance[k : k + CHUNK].clamp(max=farthest)
            s = length[:, None] * u[None] ** 2
            step = length[:, None] * (last - first)[None]
            points = eye + ray[:, None, :] * s[..., None]
            extinction = self.extinction(points, t)
            source = self._airlight(points, cos_sun[k : k + CHUNK], t, low_sun)
            if self.night or self.kind == "fog":
                beams = self._low_beams(points, ray, extinction, car)
                source = source + beams * (NIGHT_VEIL if self.night else DAY_VEIL)
            depth = (extinction * step)[..., None] * self.colour
            before = torch.cumsum(depth, 1) - depth
            scattered.append((torch.exp(-before) * (1 - torch.exp(-depth)) * source).sum(1))
            passing.append(torch.exp(-(extinction * step).sum(1)))
        return torch.cat(scattered), torch.cat(passing)

    def shadow(
        self, eye: torch.Tensor, rays: torch.Tensor, distance: torch.Tensor, sun: torch.Tensor, t: float
    ) -> torch.Tensor:
        """Get by how much the dust changes the sunlight on each visible surface, compared with that on our car."""
        height, width = distance.shape
        small = max(height // 8, 8), max(width // 8, 8)
        coarse = F.interpolate(distance.clamp(max=3000.0)[None, None], size=small, mode="nearest")[0, 0]
        direction = F.interpolate(rays.permute(2, 0, 1)[None], size=small, mode="nearest")[0].permute(1, 2, 0)
        points = (eye + direction * coarse[..., None]).reshape(-1, 3)
        points = torch.cat([points, eye[None]], 0)
        steps = 20
        length = min(700.0 / max(float(sun[2]), 0.08), 2500.0)
        r = (torch.arange(steps, device=self.device) + 0.5) / steps * length
        shares = []
        for k in range(0, points.shape[0], 4096):
            samples = points[k : k + 4096, None, :] + r[None, :, None] * sun
            shares.append(torch.exp(-(self.extinction(samples, t) * (length / steps)).sum(1)))
        shares = torch.cat(shares)
        ambient = 0.50
        factor = (ambient + (1 - ambient) * shares[:-1]) / (ambient + (1 - ambient) * float(shares[-1]))
        factor = factor.clamp(0.45, 1.5).reshape(1, 1, *small)
        return F.interpolate(gaussian_blur(factor[0], 1.0)[None], size=(height, width), mode="bilinear")[0, 0]

    def blowing_sand(self, eye: torch.Tensor, rays: torch.Tensor, distance: torch.Tensor, t: float) -> tuple:
        """Get thin snaking ribbons of sand on the ground ahead of and inside the wall: how much (H, W) and colour."""
        points = eye + rays * distance.clamp(max=200.0)[..., None]
        deep, b, _ = self._inside_dust(points, t)
        along = (points[..., :2] - self.origin) @ self.along
        near_wall = smoothstep((deep + 90.0) / 110.0)
        seed = self.seed
        meander = torch.sin(along / 2.6 + 6.0 * value_noise_2d(along / 8.0 + 0.5 * t, b / 3.0, seed + 12))
        offset = b + 1.6 * (value_noise_2d(along / 13.0 + 0.9 * t, b / 6.0, seed + 9) - 0.5) + 0.35 * meander
        fine = value_noise_2d(along / 6.0 + 3.0 * t, offset / 0.42, seed + 10)
        ribbon = 1.0 - (2.0 * fine - 1.0).abs()
        clumps = value_noise_2d(along / 21.0 + 1.6 * t, b / 2.6, seed + 11)
        pattern = smoothstep((ribbon - 0.80) / 0.18) * smoothstep((clumps - 0.42) / 0.25)
        on_ground = (rays[..., 2] < -0.015) & (distance < 140.0)
        cover = (
            0.20 * near_wall * pattern * torch.exp(-distance / 26.0) * smoothstep((distance - 2.5) / 6.0) * on_ground
        )
        return cover, torch.tensor((0.60, 0.47, 0.32), device=self.device)


def _phase(g: float, cos: torch.Tensor) -> torch.Tensor:
    """Get how much light is scattered at an angle (Henyey-Greenstein)."""
    return (1 - g * g) / (4 * math.pi * (1 + g * g - 2 * g * cos).clamp(min=1e-4) ** 1.5)
