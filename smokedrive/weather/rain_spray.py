"""Water that the wheels of moving vehicles throw up, as a trail of soft puffs behind each."""

import math

import torch
import torch.nn.functional as F

from smokedrive.scenes.actors import PERSON
from smokedrive.scenes.base import Scene
from smokedrive.weather.rain_car import CarMotion

PUFFS = 8
DENSITY = 0.24  # extinction of the first puff of a car at 25 m/s, per metre


def spray_puffs(scene: Scene, t: float, car: CarMotion, strength: float) -> list[tuple]:
    """List (middle, size, extinction) of the puffs behind all moving vehicles, ours included."""
    now = {actor.role: actor for actor in scene.actors(t)}
    before = {actor.role: actor for actor in scene.actors(t - 0.1)}
    vehicles = []  # x, y, z, yaw, speed and half the length
    for role, actor in now.items():
        if actor.model == PERSON or role not in before:
            continue
        speed = math.hypot(actor.x - before[role].x, actor.y - before[role].y) / 0.1
        vehicles.append((actor.x, actor.y, actor.z, actor.yaw, speed, 2.4))
    x, y, z = car.position  # the cameras that look back see our own
    middle = x + 1.4 * math.cos(car.yaw), y + 1.4 * math.sin(car.yaw)
    speed = math.hypot(car.velocity[0], car.velocity[1])
    vehicles.append((*middle, z, car.yaw, speed, 2.45))
    puffs = []
    for x, y, z, yaw, speed, half_length in vehicles:
        if speed < 4.0:
            continue
        amount = min((speed / 25.0) ** 2, 1.6) * strength
        for k in range(PUFFS):
            back = half_length + 0.5 + 1.5 * k * max(speed / 20.0, 0.5)
            place = (x - back * math.cos(yaw), y - back * math.sin(yaw), z + 0.35 + 0.15 * k)
            puffs.append((place, 0.50 + 0.30 * k, DENSITY * amount * 0.80**k))
    return puffs


def spray_transmission(puffs: list, origin: torch.Tensor, rays: torch.Tensor, distance: torch.Tensor) -> torch.Tensor:
    """Get the share of light that gets through the puffs to each pixel (H, W), computed at half the resolution."""
    height, width = distance.shape
    half = height // 2, width // 2
    ray = rays[::2, ::2][: half[0], : half[1]].reshape(-1, 3)
    far = distance[::2, ::2][: half[0], : half[1]].reshape(-1)
    depth = torch.zeros(ray.shape[0], device=distance.device)
    for place, size, extinction in puffs:
        centre = torch.as_tensor(place, device=distance.device, dtype=torch.float32) - origin
        if float(centre.norm()) > 220.0:
            continue
        along = ray @ centre
        miss = (centre @ centre - along * along).clamp(min=0)
        k = 1.0 / (math.sqrt(2) * size)
        inside = torch.erf((far - along) * k) - torch.erf(-along * k)
        depth += extinction * size * math.sqrt(math.pi / 2) * torch.exp(-miss / (2 * size * size)) * inside
    share = torch.exp(-depth).reshape(1, 1, *half)
    return F.interpolate(share, size=(height, width), mode="bilinear", align_corners=False)[0, 0]
