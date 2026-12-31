"""Where our car is and how it moves, and the light that its headlights throw."""

import math

import numpy as np
import torch

from smokedrive.scenes.road import Road
from smokedrive.smoke.noise import smoothstep
from smokedrive.weather.night_light import low_beam
from smokedrive.weather.rain_conditions import HEADLIGHTS_OF_RAIN, RainCondition


class CarMotion:
    """Our car as the rain needs it: position, velocity and direction, worked out from one position per step.

    frame counts the steps so far.
    """

    def __init__(self, road: Road):
        """Start before the first step."""
        self.road = road
        self.position = self.t = self.yaw = self.s = None
        self.velocity = np.zeros(3)
        self.frame = 0

    def follow(self, t: float, position: tuple[float, float, float]):
        """Take over where the car is at this moment."""
        if self.position is not None and t > self.t + 1e-6:
            velocity = (np.asarray(position) - np.asarray(self.position)) / (t - self.t)
            if np.linalg.norm(velocity) < 80:
                self.velocity = velocity
            if np.hypot(velocity[0], velocity[1]) > 0.5:
                self.yaw = math.atan2(velocity[1], velocity[0])
        if self.t is None or t != self.t:
            self.position, self.t = position, t
            self.s = float(self.road.project(position[0], position[1], self.s)[0])
            if self.yaw is None:
                self.yaw = float(self.road.centre_line(self.s)[3])
            self.frame += 1

    @property
    def speed(self) -> float:
        """Get the speed of the car in m/s."""
        return float(np.linalg.norm(self.velocity))


def headlight_light(points: torch.Tensor, car: CarMotion, condition: RainCondition) -> torch.Tensor:
    """Get how brightly our headlights light world points (N, 3); 1 is at 10 m in the middle of the beam."""
    device = points.device
    out = torch.zeros(points.shape[0], device=device)
    if condition.our_headlights <= 0:
        return out
    cos, sin = math.cos(car.yaw), math.sin(car.yaw)
    x, y, z = car.position
    for ahead, left, up in HEADLIGHTS_OF_RAIN:
        lamp = [x + ahead * cos - left * sin, y + ahead * sin + left * cos, z + up]
        offset = points - torch.tensor(lamp, device=device, dtype=torch.float32)
        far = offset.norm(dim=1).clamp(min=0.5)
        if condition.night:  # the shape of the lights that the simulator uses at night
            forward, side = offset[:, 0] * cos + offset[:, 1] * sin, -offset[:, 0] * sin + offset[:, 1] * cos
            yaw = torch.atan2(side, forward.clamp(min=1e-3))
            pitch = torch.asin((offset[:, 2] / far).clamp(-1, 1))
            out = out + low_beam(yaw, pitch, torch) * (forward > 0.3) * 100.0 / (far * far)
        else:  # a wide cone, aimed slightly down
            axis = [cos * math.cos(0.07), sin * math.cos(0.07), -math.sin(0.07)]
            towards = (offset @ torch.tensor(axis, device=device, dtype=torch.float32)) / far
            edge, middle = math.cos(math.radians(34)), math.cos(math.radians(16))
            out = out + smoothstep((towards - edge) / (middle - edge)) * 100.0 / (far * far)
    return out * 0.5


def pixels_per_radian(directions: torch.Tensor) -> float:
    """Get the pixels per radian in the middle of an image, measured on its rays (H, W, 3)."""
    height, width = directions.shape[:2]
    across = directions[height // 2, width // 2 + 8] - directions[height // 2, width // 2 - 8]
    return 16.0 / float(across.norm())
