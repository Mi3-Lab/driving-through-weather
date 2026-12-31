"""Runs ORION's own CARLA agent (github.com/xiaomi-mlab/Orion, team_code/orion_b2d_agent.py) without CARLA.

Only tick(), where the agent reads its sensors, is replaced. The image preprocessing, the model and the controller are
the authors' code.
"""

from __future__ import annotations  # for Python 3.8, which ORION's own instructions install

from collections import deque
from enum import IntEnum
from pathlib import Path

import cv2
import numpy as np
import torch
from orion_b2d_agent import OrionAgent, RoutePlanner

from smokedrive.paths import required_setting

CONFIG = "adzoo/orion/configs/orion_stage3_agent.py"
CHECKPOINT = Path(required_setting("ORION_ROOT")) / "ckpt_orion" / "Orion.pth"
FRAMES_PER_STEP = 2  # the agent counts frames of 0.05 s, we give it one every 0.1 s


class RoadOption(IntEnum):
    """CARLA's road commands, without the ones for changing lanes."""

    LEFT = 1
    RIGHT = 2
    STRAIGHT = 3
    FOLLOW = 4


class Agent(OrionAgent):
    """ORION's CARLA agent, with our own images and sensor values."""

    def __init__(self):
        """Load the model with the agent's own setup."""
        self.setup(f"{CONFIG}+{CHECKPOINT}+orion")
        self.initialized = True
        self.metric_info = {}

    def get_metric_info(self) -> dict:
        """Return no metrics, because CARLA is not running."""
        return {}

    def start(self, route: np.ndarray, commands: list[str]):
        """Begin a new drive."""
        self._route_planner = RoutePlanner(4.0, 50.0)
        self._route_planner.route = deque(
            (point, RoadOption[command.upper()]) for point, command in zip(route, commands)
        )
        self.step = -FRAMES_PER_STEP
        self.prev_control = None
        self.model.pts_bbox_head.reset_memory()
        self.model.map_head.reset_memory()
        self.pidcontroller = type(self.pidcontroller)()

    def tick(self, sensors: dict) -> dict:
        """Prepare the sensor values for the agent, which would normally read them from CARLA."""
        self.step += FRAMES_PER_STEP
        (_, command), (next_point, next_command) = self._route_planner.run_step(sensors["pos"])
        images = {name: with_jpeg_artefacts(image) for name, image in sensors["images"].items()}
        return {
            **sensors,
            "imgs": images,
            "gps": None,
            "bev": None,
            "command_curr": command,
            "command_near": next_command,
            "command_near_xy": next_point,
        }


def with_jpeg_artefacts(image: np.ndarray) -> np.ndarray:
    """Compress and decompress an image, because ORION was trained on JPEG images."""
    _, jpeg = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 20])
    return cv2.imdecode(jpeg, cv2.IMREAD_COLOR)


class Model:
    """Runs ORION's agent step by step."""

    def __init__(self):
        """Load the agent."""
        self.agent = Agent()

    def start(self, route: np.ndarray, commands: list[str]):
        """Begin a new drive."""
        self.agent.start(route, commands)

    @torch.no_grad()
    def plan(
        self,
        images: dict,
        position: np.ndarray,
        compass: float,
        speed: float,
        acceleration: np.ndarray,
        angular_velocity: np.ndarray,
    ) -> dict:
        """Run the agent for one step."""
        sensors = {
            "images": images,
            "pos": position,
            "compass": compass,
            "speed": np.float64(speed),
            "acceleration": acceleration,
            "angular_velocity": angular_velocity,
        }
        control = self.agent.run_step(sensors, 0)
        return {
            "points": np.array(self.agent.pid_metadata["plan"], float),
            "throttle": float(control.throttle),
            "brake": float(control.brake),
        }
