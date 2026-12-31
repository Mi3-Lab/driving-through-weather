"""ORION (7B), a CARLA model with six cameras and a memory of earlier frames.

Input: six images, exact motion of the car and a sparse route. Output: a point every 0.5 s for 3 s, and the throttle and
brake that ORION's own controller derives from them. As in CARLA the car follows ORION's path with the speed that
throttle and brake give; only the steering is done by our controller. ORION does not explain its plans.
"""

import math
import os

import cv2
import numpy as np

from smokedrive.config import STEP, RunConfig
from smokedrive.drivers.policy import Observation, Plan, Policy, turned_by
from smokedrive.drivers.trajectories import accelerate, follow_path, with_height
from smokedrive.drivers.worker import ModelProcess
from smokedrive.models.carla import CENTRE, route_commands, route_points
from smokedrive.paths import required_setting
from smokedrive.scenes.base import Scene

CAMERAS = {
    "ORION_F": "CAM_FRONT",
    "ORION_FL": "CAM_FRONT_LEFT",
    "ORION_FR": "CAM_FRONT_RIGHT",
    "ORION_B": "CAM_BACK",
    "ORION_BL": "CAM_BACK_LEFT",
    "ORION_BR": "CAM_BACK_RIGHT",
}
IMAGE_SIZE = (1600, 900)
LIDAR = CENTRE - 0.39  # metres from the rear axle to the origin of ORION's output
GRAVITY = 9.8  # as in the authors' code


class Orion(Policy):
    """Connects ORION to the simulation."""

    cameras = list(CAMERAS)
    image_history = 1

    def __init__(self):
        """Start the model in its own environment."""
        root, bench2drive = required_setting("ORION_ROOT"), required_setting("BENCH2DRIVE_ROOT")
        repo = os.path.join(root, "repo")
        paths = [
            os.path.join(root, "shim"),  # holds a link Bench2DriveZoo -> repo, the name ORION's config expects
            repo,
            os.path.join(repo, "team_code"),
            os.path.join(bench2drive, "leaderboard"),
            os.path.join(bench2drive, "scenario_runner"),
            required_setting("CARLA_PYTHONAPI"),
        ]
        self.model = ModelProcess(
            "smokedrive.models.orion.worker",
            required_setting("ORION_PYTHON"),
            paths,
            folder=repo,
            environment={"IS_BENCH2DRIVE": "1"},
        )

    def start(self, config: RunConfig, scene: Scene):
        """Give the model the route and clear its memory."""
        s, points = route_points(scene)
        self.model.start(route=points * [1.0, -1.0], commands=route_commands(scene, s))
        self.before = None

    def plan(self, observation: Observation) -> Plan:
        """Ask ORION for a path, throttle and brake, and turn them into a plan."""
        result = self.model.plan(
            images={name: model_image(observation.images[camera][-1][1]) for camera, name in CAMERAS.items()},
            position=np.array([observation.x, -observation.y]),
            compass=math.pi / 2 - observation.yaw,
            speed=observation.speed,
            **self.inertial_sensor(observation),
        )
        # ORION's points: x to the right, y forward
        points = np.stack([result["points"][:, 1], -result["points"][:, 0]], 1)
        points = np.vstack([[0.0, 0.0], points]) + [LIDAR, 0.0]
        acceleration = carla_acceleration(result["throttle"], result["brake"], observation.speed)
        positions, yaw = follow_path(points, accelerate(observation.speed, acceleration), reference=LIDAR)
        notes = {"throttle": result["throttle"], "brake": result["brake"]}
        return Plan(with_height(positions), turned_by(yaw), raw=result["points"], notes=notes)

    def inertial_sensor(self, observation: Observation) -> dict:
        """Work out acceleration and turning rate in CARLA's axes, where y points to the right."""
        speed, yaw = observation.speed, observation.yaw
        speed_before, yaw_before = self.before or (speed, yaw)
        self.before = speed, yaw
        turned = yaw - yaw_before
        yaw_rate = math.atan2(math.sin(turned), math.cos(turned)) / STEP
        return {
            "acceleration": np.array([(speed - speed_before) / STEP, -speed * yaw_rate, GRAVITY]),
            "angular_velocity": np.array([0.0, 0.0, -yaw_rate]),
        }

    def close(self):
        """Stop the model."""
        self.model.close()


def model_image(image: np.ndarray) -> np.ndarray:
    """Make the image look like one from CARLA: 1600x900, with the channels in the order blue, green, red."""
    return cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()


def carla_acceleration(throttle: float, brake: float, speed: float) -> float:
    """Work out what the pedals do in CARLA, fitted to recorded drives of CARLA's Lincoln."""
    acceleration = -6.0 * brake if brake > 0 else 2.947 * throttle - 0.071 * throttle * speed - 1.087
    return 0.0 if speed < 0.1 and acceleration < 0 else acceleration
