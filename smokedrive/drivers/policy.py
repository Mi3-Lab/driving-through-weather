"""The interface between the simulator and a driving model. Implement Policy to test your own model.

Conventions
    images     1920x1080 RGB, uint8, with smoke and camera noise already applied
    car frame  x forward, y left, z up, origin on the ground below the rear axle
    plan       future positions of the car in the car frame, 0.1 s apart, the first one 0.1 s from now
"""

import math
from dataclasses import dataclass, field

import numpy as np

from smokedrive.config import SURROUND_FRONT, RunConfig
from smokedrive.scenes.base import Scene

MIN_POINTS = 20  # 2 s of plan, which is how far the controller looks ahead


@dataclass
class Observation:
    """What a model may use to plan.

    images   {camera: [(timestamp in microseconds, image), ...]}, oldest first, 0.1 s apart
    poses    last poses of the car, 0.1 s apart: (timestamp, x, y, z, qw, qx, qy, qz) in the world frame
    x, y, yaw, speed   the car now, in the world frame
    route    points on the centre of our lane for the next 80 m, in the car frame
    step     number of the image, 0.1 s apart
    seed     for the random numbers of the model, another one in each step
    in_turn  whether the car is turning left or right at a junction
    """

    step: int
    images: dict
    poses: list
    x: float
    y: float
    yaw: float
    speed: float
    route: np.ndarray
    seed: int
    in_turn: bool = False

    def to_car(self, points: np.ndarray) -> np.ndarray:
        """Convert world points to the car frame."""
        dx, dy = np.asarray(points, float).T - np.array([[self.x], [self.y]])
        cos, sin = math.cos(self.yaw), math.sin(self.yaw)
        return np.stack([cos * dx + sin * dy, -sin * dx + cos * dy], 1)

    def to_world(self, points: np.ndarray) -> np.ndarray:
        """Convert points from the car frame to the world."""
        x, y = np.asarray(points, float).T
        cos, sin = math.cos(self.yaw), math.sin(self.yaw)
        return np.stack([self.x + cos * x - sin * y, self.y + sin * x + cos * y], 1)


@dataclass
class Plan:
    """Where the model wants to go.

    positions (N, 3) and rotations (N, 3, 3); without rotations they follow from the path.

    raw    the model's own output as an array, if `positions` were derived from it, for the log
    notes  anything worth logging
    """

    positions: np.ndarray
    rotations: np.ndarray = None
    reasoning: str = ""
    raw: np.ndarray = None
    notes: dict = field(default_factory=dict)

    def __post_init__(self):
        """Convert everything to arrays, check them, and get the rotations from the path if there are none."""
        self.positions = np.asarray(self.positions, np.float64)
        shape = self.positions.shape
        if len(shape) != 2 or shape[1] != 3 or shape[0] < MIN_POINTS:
            raise ValueError(f"a plan needs at least {MIN_POINTS} points with x, y and z, not the shape {shape}")
        if not np.isfinite(self.positions).all():
            raise ValueError("the positions of a plan contain NaN or infinite values")
        if self.rotations is None:
            self.rotations = turned_by(_yaw_along(self.positions[:, :2]))
        self.rotations = np.asarray(self.rotations, np.float64)
        if self.rotations.shape != (shape[0], 3, 3) or not np.isfinite(self.rotations).all():
            raise ValueError(f"the rotations of a plan must be {shape[0]} finite 3x3 matrices, one for each point")


def _yaw_along(path: np.ndarray) -> np.ndarray:
    """Get the direction of the path at each point. A car that stops keeps the direction it had."""
    steps = np.diff(np.vstack([np.zeros(2), path]), axis=0)
    yaw = np.arctan2(steps[:, 1], steps[:, 0])
    moving = np.hypot(*steps.T) > 1e-3
    last_moving = np.maximum.accumulate(np.where(moving, np.arange(len(yaw)), -1))
    return np.where(last_moving >= 0, yaw[last_moving], 0.0)


class Policy:
    """A driving model.

    cameras        images the model needs, see data/rigs
    image_history  number of images per camera the model needs before it can plan, and gets with each observation
    """

    cameras = SURROUND_FRONT
    image_history = 4

    def start(self, config: RunConfig, scene: Scene):
        """Called once before a run begins, for example to reset a memory."""

    def plan(self, observation: Observation) -> Plan:
        """Decide where to drive, given what the car sees and how it moves."""
        raise NotImplementedError

    def close(self):
        """Called once after the run."""


class ConstantSpeed(Policy):
    """Drives straight on at the current speed: an example of the interface, not a good driver."""

    image_history = 1

    def plan(self, observation: Observation) -> Plan:
        """Plan to go straight ahead at the current speed."""
        distance = np.arange(1, 65) * 0.1 * max(observation.speed, 0.5)
        return Plan(np.stack([distance, np.zeros(64), np.zeros(64)], 1), reasoning="constant speed")


def turned_by(yaw: np.ndarray) -> np.ndarray:
    """Make rotation matrices for a list of yaw angles."""
    rotations = np.zeros((len(yaw), 3, 3))
    rotations[:, 0, 0] = rotations[:, 1, 1] = np.cos(yaw)
    rotations[:, 1, 0], rotations[:, 0, 1] = np.sin(yaw), -np.sin(yaw)
    rotations[:, 2, 2] = 1.0
    return rotations


def pose_yaw(pose: tuple) -> float:
    """Get the yaw angle of a pose."""
    w, x, y, z = pose[4:8]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
