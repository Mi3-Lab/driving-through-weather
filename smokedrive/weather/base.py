"""Puts the weather of a scene into the camera images before a driving model sees them.

`load_weather` creates the weather of a run. In every step the driver process calls `update` once and then `compose` for
each camera, always in the same order. Clear weather goes the same way, so both differ only by the weather.
"""

import importlib
import math
from dataclasses import dataclass

import numpy as np
import torch

from smokedrive.scenes.base import Scene
from smokedrive.smoke.camera import Camera


@dataclass
class View:
    """What one camera sees at one moment, without weather.

    camera       name of the camera
    lens         its calibration, see rig.py
    rgb          the image (H, W, 3), 8 bit
    distance     of every pixel, in metres along its ray (H, W); 60 km for the sky
    directions   in which the pixels look, as unit vectors in the world (H, W, 3)
    origin       position of the camera in the world
    rotation     from the camera frame to the world (3, 3)
    t            time in seconds
    """

    camera: str
    lens: dict
    rgb: np.ndarray
    distance: np.ndarray
    directions: torch.Tensor
    origin: np.ndarray
    rotation: torch.Tensor
    t: float

    @property
    def scale(self) -> tuple[float, float]:
        """Get the size of the image compared with the calibration, across and down."""
        height, width = self.distance.shape
        return width / self.lens["resolution"][0], height / self.lens["resolution"][1]

    @property
    def focal_length(self) -> float:
        """Get how many pixels one radian takes up in the middle of the image."""
        full = self.lens["fx"] if self.lens.get("model") == "pinhole" else self.lens["angle_to_pixeldist_poly"][1]
        return float(full) * self.scale[0]

    def project(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Find the pixel of each world point: column, row, distance, and whether the lens can see in that direction."""
        across, down = self.scale
        local = (points - torch.as_tensor(self.origin, device=points.device)) @ self.rotation
        distance = local.norm(dim=1).clamp(min=1e-3)
        if self.lens.get("model") == "pinhole":
            ahead = local[:, 2].clamp(min=1e-3)
            column = (self.lens["fx"] * local[:, 0] / ahead + self.lens["cx"]) * across - 0.5
            row = (self.lens["fy"] * local[:, 1] / ahead + self.lens["cy"]) * down - 0.5
            return column, row, distance, local[:, 2] > 1e-3
        angle = torch.acos((local[:, 2] / distance).clamp(-1, 1))
        radius = sum(float(c) * angle**i for i, c in enumerate(self.lens["angle_to_pixeldist_poly"])) * across
        sideways = torch.hypot(local[:, 0], local[:, 1]).clamp(min=1e-6)
        column = self.lens["principal_point"][0] * across + radius * local[:, 0] / sideways - 0.5
        row = self.lens["principal_point"][1] * down + radius * local[:, 1] / sideways - 0.5
        return column, row, distance, angle < self.lens["max_angle"]


class Weather:
    """The weather of one run. Each module in weather/ has its own subclass."""

    def __init__(self, scene: Scene, condition: str, seed: int = 0, device: str | torch.device = "cuda"):
        """Remember what the weather depends on."""
        self.scene, self.condition, self.seed = scene, condition, seed
        self.device = torch.device(device)

    def start(self, sun_direction: list[float], lamps: list[dict]):
        """Take over what only the simulator knows: where the sun is, and the lamps listed by the world."""
        self.sun_direction, self.lamps = np.asarray(sun_direction), lamps

    def update(self, t: float, car: dict) -> float:
        """Get ready for the images of this moment and return the share of sunlight that reaches the car."""
        return 1.0

    def compose(self, view: View) -> torch.Tensor:
        """Add the weather to an image and return it in linear colours (3, H, W)."""
        raise NotImplementedError

    def make_camera(self, shape: tuple[int, int]) -> Camera:
        """Create the model of one camera, which turns linear colours into the finished picture."""
        return Camera(shape, seed=self.seed, device=self.device)

    def visibility(self, t: float) -> float:
        """Get how far one can see, in metres."""
        return math.inf

    def transmission_to(self, eye: np.ndarray, points: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Get the share of light that reaches a camera from each point, and how far away the point is."""
        distance = np.linalg.norm(np.asarray(points, float) - np.asarray(eye, float), axis=1)
        return np.ones(len(distance)), distance


def load_weather(scene: Scene, condition: str, seed: int = 0, device: str | torch.device = "cuda") -> Weather:
    """Create the weather of a run."""
    return importlib.import_module(f"smokedrive.weather.{scene.weather}").make(scene, condition, seed, device)
