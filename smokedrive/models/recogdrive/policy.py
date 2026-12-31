"""ReCogDrive (2B, trained by reinforcement learning on NAVSIM).

Input: the front nuPlan image, four past poses (2 Hz), velocity, acceleration and a driving direction. Output: a pose
every 0.5 s for 4 s. ReCogDrive does not explain its plans.
"""

import math
import os

import numpy as np

from smokedrive.config import RunConfig
from smokedrive.drivers.navigation import direction
from smokedrive.drivers.policy import Observation, Plan, Policy, pose_yaw, turned_by
from smokedrive.drivers.trajectories import limit_braking, resample, with_height
from smokedrive.drivers.worker import ModelProcess
from smokedrive.models.image_files import ImageFiles
from smokedrive.paths import required_setting
from smokedrive.scenes.base import Scene


class ReCogDrive(Policy):
    """Connects ReCogDrive to the simulation."""

    cameras = ["CAM_F0"]
    image_history = 16

    def __init__(self):
        """Start the model in its own environment."""
        root = required_setting("RECOGDRIVE_ROOT")
        paths = [os.path.join(root, "repo"), required_setting("NUPLAN_DEVKIT")]
        self.model = ModelProcess("smokedrive.models.recogdrive.worker", required_setting("RECOGDRIVE_PYTHON"), paths)

    def start(self, config: RunConfig, scene: Scene):
        """Get ready for a new run."""
        self.files = ImageFiles(config.path("model_images"))

    def plan(self, observation: Observation) -> Plan:
        """Ask ReCogDrive for a trajectory."""
        history, velocity, acceleration = past_motion(observation.poses)
        result = self.model.plan(
            image=self.files.paths(observation.images, ages=[0])["CAM_F0"][0],
            history=history,
            velocity=velocity,
            acceleration=acceleration,
            direction=direction(observation),
            seed=observation.seed + observation.step,  # the seed already counts the steps; kept for equal results
        )
        positions, yaw = limit_braking(*resample(result["trajectory"], spacing=0.5), observation.speed)
        return Plan(with_height(positions), turned_by(yaw), raw=result["trajectory"])

    def close(self):
        """Stop the model."""
        self.model.close()


def past_motion(poses: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Get four poses from the last 1.5 s, and the velocity and acceleration now."""
    poses = np.array(poses[-16:], float)
    yaw = np.unwrap([pose_yaw(pose) for pose in poses])
    cos, sin = math.cos(yaw[-1]), math.sin(yaw[-1])
    positions = (poses[:, 1:3] - poses[-1, 1:3]) @ np.array([[cos, -sin], [sin, cos]])
    turned = (yaw - yaw[-1] + math.pi) % (2 * math.pi) - math.pi
    history = np.column_stack([positions, turned])[[0, 5, 10, 15]]

    steps = np.linalg.norm(np.diff(poses[:, 1:3], axis=0), axis=1) / (np.diff(poses[:, 0]) / 1e6)
    speed, speed_before = steps[-1], steps[-6]
    yaw_rate = (yaw[-1] - yaw[-6]) / 0.5
    return history, np.array([speed, 0.0]), np.array([(speed - speed_before) / 0.5, speed * yaw_rate])
