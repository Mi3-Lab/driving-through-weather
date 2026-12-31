"""Snow near the ground: blown along by the wind, raised by tyres, and lying on cars, rails and branches."""

import math
from collections import deque

import numpy as np
import torch

from smokedrive.imaging import luma_of
from smokedrive.scenes.actors import PERSON, ActorState
from smokedrive.scenes.snow_road import SnowRoad
from smokedrive.smoke.noise import value_noise

LAYER_HEIGHT = 0.45  # metres in which the blowing snow gets thinner by a factor e
# metres up to which it is drawn; on the pass the road soon bends away from the plane that stands for the ground
BLOWING_REACH = {"alpine": 70.0, "prairie": 200.0}
# metres from the centre line up to which it lies; beside the pass there is rock on the left and a valley on the right
BLOWING_WIDTH = {"alpine": 9.0, "prairie": math.inf}
# rays that end so many metres below the road are not in the layer: in the valley, or over the fields
BELOW_LAYER = {"alpine": 8.0, "prairie": 1.4}
STREAK_WIDTH = 0.9  # metres
MEAN_STREAK = 0.89  # average of _streaks
HISTORY = 24  # steps for which the places of moving vehicles are kept


class GroundPlane:
    """The plane of the road under our car."""

    def __init__(self, road: SnowRoad, car: dict, device: torch.device):
        """Lay the plane through the place of the car, as steep as the road is there."""
        s, self.lateral = road.project(car["x"], car["y"])
        heading = float(road.centre_line(s)[3])
        rise = float(road.centre_line(s + 2.0)[2] - road.centre_line(s - 2.0)[2]) / 4.0
        normal = np.array([-rise * math.cos(heading), -rise * math.sin(heading), 1.0])
        normal /= np.linalg.norm(normal)
        self.point = torch.tensor([car["x"], car["y"], car["z"]], device=device, dtype=torch.float32)
        self.normal = torch.tensor(normal, device=device, dtype=torch.float32)
        self.left = torch.tensor([-math.sin(heading), math.cos(heading), 0.0], device=device, dtype=torch.float32)

    def height(self, points: torch.Tensor) -> torch.Tensor:
        """Get the height of points above the plane."""
        return (points - self.point) @ self.normal

    def distance_beside(self, eye: torch.Tensor, rays: torch.Tensor, width: float) -> torch.Tensor:
        """Get how far each ray goes until it is `width` metres beside the centre line of the road."""
        sideways = rays @ self.left
        start = self.lateral + (eye - self.point) @ self.left
        room = torch.where(sideways > 0, width - start, width + start).clamp(min=0.0)
        return room / sideways.abs().clamp(min=1e-6)


class BlowingSnow:
    """A thin layer of snow that the wind blows over the ground in streaks."""

    def __init__(self, density: float, road: str, wind: np.ndarray, seed: int, device: torch.device):
        """Set up the layer."""
        self.density, self.seed = density, seed
        self.reach, self.width, self.below = BLOWING_REACH[road], BLOWING_WIDTH[road], BELOW_LAYER[road]
        self.wind = torch.tensor(wind, device=device, dtype=torch.float32)
        self.speed = max(float(self.wind.norm()), 0.1)

    def optical_depth(
        self, eye: torch.Tensor, rays: torch.Tensor, distance: torch.Tensor, ground: GroundPlane, t: float
    ) -> torch.Tensor:
        """Get how much of the layer each ray passes through."""
        length = torch.minimum(distance, ground.distance_beside(eye, rays, self.width)).clamp(max=self.reach)
        ends = eye + rays * length[:, None]
        start, end = ground.height(eye).clamp(min=0.05), ground.height(ends).clamp(min=0.0)
        low, high = torch.minimum(start.expand_as(end), end), torch.maximum(start.expand_as(end), end)
        rise = high - low
        at_low, at_high = torch.exp(-low / LAYER_HEIGHT), torch.exp(-high / LAYER_HEIGHT)
        amount = torch.where(rise > 1e-3, LAYER_HEIGHT * (at_low - at_high) / rise.clamp(min=1e-3), at_low) * length
        # the more streaks a ray passes through, the less of the pattern is left: `amount` is its way through the layer
        passed = amount * (rays[:, 0] * self.wind[1] - rays[:, 1] * self.wind[0]).abs() / self.speed / STREAK_WIDTH
        contrast = (1 + passed) ** -0.5
        height = ground.height(eye + rays * distance.clamp(max=400.0)[:, None])
        amount = amount * ((height + self.below) / self.below).clamp(0.0, 1.0)
        # rays that end on the ground within the layer show the streaks there; others pass through many of them
        near = eye + rays * length.clamp(max=30.0)[:, None]
        in_air = (height.abs() / 0.5 + (distance - length) / 10.0).clamp(max=1.0)
        streaks = MEAN_STREAK + (self._streaks(ends, t) - MEAN_STREAK) * contrast
        pattern = streaks * self._gusts(ends, t) * (1 - in_air)
        return self.density * (pattern + MEAN_STREAK * self._gusts(near, t) * in_air) * amount

    def _streaks(self, points: torch.Tensor, t: float) -> torch.Tensor:
        """Get how much snow is in the narrow streaks along the wind."""
        along, across = self._along_wind(points, t)
        q = torch.stack([along / 9.0, across / STREAK_WIDTH, torch.full_like(along, 0.3 * t)], -1)
        noise = 0.65 * value_noise(q, self.seed + 31) + 0.35 * value_noise(q * 2.3, self.seed + 32)
        return 0.25 + 1.75 * ((noise - 0.42) / 0.25).clamp(0, 1) ** 1.3

    def _gusts(self, points: torch.Tensor, t: float) -> torch.Tensor:
        """Get how much snow the gusts of the wind carry, over some tens of metres."""
        along, across = self._along_wind(points, t)
        q = torch.stack([along / 70.0, across / 45.0, torch.full_like(along, 0.12 * t)], -1)
        return (0.45 + 1.1 * value_noise(q, self.seed + 33)) ** 2 * 1.6

    def _along_wind(self, points: torch.Tensor, t: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Get the places of points along and across the wind, in snow that moves with it."""
        x, y = self.wind / self.speed
        return points[:, 0] * x + points[:, 1] * y - 0.6 * self.speed * t, -points[:, 0] * y + points[:, 1] * x


class RaisedSnow:
    """Clouds of snow behind every moving vehicle, which drift away with the wind."""

    def __init__(self, density: float, wind: np.ndarray, device: torch.device):
        """Start without any vehicles."""
        self.density, self.wind, self.device = density, wind, device
        self.places = {}  # role -> the last (t, x, y, z)

    def follow(self, t: float, actors: list[ActorState]):
        """Remember where the vehicles are now."""
        for actor in actors:
            if actor.model != PERSON:
                places = self.places.setdefault(actor.role, deque(maxlen=HISTORY))
                places.append((t, actor.x, actor.y, actor.z))

    def optical_depth(
        self, eye: torch.Tensor, rays: torch.Tensor, distance: torch.Tensor, t: float
    ) -> torch.Tensor | None:
        """Get how much raised snow each ray passes through, or None if there is none."""
        total = None
        for middle, size, density in self._clouds(t):
            to_middle = torch.tensor(middle, device=self.device, dtype=torch.float32) - eye
            along = rays @ to_middle
            missed_by = (to_middle @ to_middle - along * along).clamp(min=0)
            amount = density * math.sqrt(2 * math.pi) * size * torch.exp(-missed_by / (2 * size * size))
            amount = amount * torch.sigmoid((distance - along) / size) * (along > 0)
            total = amount if total is None else total + amount
        return total

    def _clouds(self, t: float) -> list[tuple[list[float], float, float]]:
        """List the clouds as middle, size and density. Each vehicle leaves one every quarter of a second."""
        clouds = []
        for places in self.places.values():
            if self.density <= 0 or len(places) < 3:
                continue
            times, *axes = np.array(places).T
            for age in 0.25 * np.arange(1, 7):
                if t - age < times[0] + 0.1:
                    break
                x, y, z = (np.interp(t - age, times, axis) for axis in axes)
                before = [np.interp(t - age - 0.1, times, axis) for axis in axes]
                speed = math.dist((x, y, z), before) / 0.1
                if speed < 3.0:
                    continue
                middle = [x + 0.5 * age * self.wind[0], y + 0.5 * age * self.wind[1], z + 0.5 + 0.5 * age]
                density = self.density * 0.15 * min(speed / 15.0, 1.5) ** 2 * math.exp(-age / 0.9)
                clouds.append((middle, 0.6 + 0.9 * age, density))
        return clouds


def cover_tops(
    surface: torch.Tensor,
    distance: torch.Tensor,
    rays: torch.Tensor,
    eye: torch.Tensor,
    ground: GroundPlane,
    tint: torch.Tensor,
    white: float,
    seed: int,
) -> torch.Tensor:
    """Lay snow of a tint and brightness on all that faces up above the road nearby, such as the roofs of cars."""
    height, width = distance.shape
    points = (eye + rays * distance.reshape(-1, 1).clamp(max=200.0)).reshape(height, width, 3)
    right, down = torch.zeros_like(points), torch.zeros_like(points)
    right[:, 1:-1] = points[:, 2:] - points[:, :-2]
    down[1:-1] = points[2:] - points[:-2]
    normal = torch.cross(right, down, dim=-1)
    upward = normal[..., 2].abs() / normal.norm(dim=-1).clamp(min=1e-6)
    noise = value_noise((points * 2.2).reshape(-1, 3), seed + 41).reshape(height, width)
    share = ((upward - 0.72) / 0.18).clamp(0, 1) * ((ground.height(points) - 0.50) / 0.25).clamp(0, 1)
    share = share * ((52.0 - distance) / 14.0).clamp(0, 1) * _is_smooth(distance)
    share = (share * (0.35 + 0.9 * noise)).clamp(0, 1) * 0.9
    # what is as bright as snow already stays as it is
    brightness = luma_of(*surface.unbind(-1))
    share = (share.reshape(-1) * ((white * 0.95 - brightness) / (0.3 * white + 1e-3)).clamp(0, 1))[:, None]
    return surface * (1 - share) + tint * white * (0.80 + 0.25 * noise.reshape(-1, 1)) * share


def _is_smooth(distance: torch.Tensor) -> torch.Tensor:
    """Tell for each pixel whether its neighbours belong to the same surface."""
    smooth = torch.zeros_like(distance, dtype=torch.bool)
    middle = distance[1:-1, 1:-1]
    sideways = (distance[1:-1, 2:] - distance[1:-1, :-2]).abs() < 0.10 * middle
    upwards = (distance[2:, 1:-1] - distance[:-2, 1:-1]).abs() < 0.10 * middle
    smooth[1:-1, 1:-1] = sideways & upwards
    return smooth
