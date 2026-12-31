"""Qwen-Drive 1.0 (4B) with its planner trained by reinforcement learning, in the mode that reasons before it plans.

Input: four images (2 Hz) of three nuPlan cameras, past motion and a driving direction. Output: a pose every 0.1 s for
5 s.
"""

import os

import numpy as np

from smokedrive.config import RunConfig
from smokedrive.drivers.navigation import direction
from smokedrive.drivers.policy import Observation, Plan, Policy, pose_yaw, turned_by
from smokedrive.drivers.trajectories import resample, with_height
from smokedrive.drivers.worker import ModelProcess
from smokedrive.models.image_files import ImageFiles
from smokedrive.paths import required_setting
from smokedrive.scenes.base import Scene

IMAGES = (15, 10, 5, 0)  # ages in steps of 0.1 s


class QwenDrive(Policy):
    """Connects Qwen-Drive to the simulation."""

    cameras = ["CAM_F0", "CAM_L0", "CAM_R0"]
    image_history = 16

    def __init__(self):
        """Start the model in its own environment."""
        self.model = ModelProcess(
            "smokedrive.models.qwendrive.worker", required_setting("QWENDRIVE_PYTHON"), environment=compiler_settings()
        )

    def start(self, config: RunConfig, scene: Scene):
        """Get ready for a new run."""
        self.files = ImageFiles(config.path("model_images"))

    def plan(self, observation: Observation) -> Plan:
        """Ask Qwen-Drive for a trajectory."""
        history, velocity, acceleration = past_motion(observation.poses)
        images = self.files.paths(observation.images, IMAGES)
        result = self.model.plan(
            images=[images[camera] for camera in self.cameras],
            history=history,
            velocity=velocity,
            acceleration=acceleration,
            direction=direction(observation),
            seed=observation.seed,
        )
        # The first points of the raw output lag behind the car. The model was trained and scored on every fifth
        # point, so only those are used.
        positions, yaw = resample(result["trajectory"][4::5], spacing=0.5)
        return Plan(with_height(positions), turned_by(yaw), result["reasoning"], raw=result["trajectory"])

    def close(self):
        """Stop the model."""
        self.model.close()


def past_motion(poses: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Get the poses, velocity and acceleration of the car over the last 1.5 s."""
    poses = np.array(poses[-16:], float)
    times = (poses[:, 0] - poses[-1, 0]) / 1e6
    yaw = np.unwrap([pose_yaw(pose) for pose in poses])
    cos, sin = np.cos(yaw[-1]), np.sin(yaw[-1])
    positions = (poses[:, 1:3] - poses[-1, 1:3]) @ np.array([[cos, -sin], [sin, cos]])
    velocity = np.gradient(positions, times, axis=0, edge_order=2)
    acceleration = np.gradient(velocity, times, axis=0, edge_order=2)
    turned = yaw - yaw[-1]
    return np.column_stack([positions, turned]), _turn_back(velocity, turned), _turn_back(acceleration, turned)


def _turn_back(vectors: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Rotate vectors by minus the given angles."""
    cos, sin = np.cos(yaw), np.sin(yaw)
    x, y = vectors.T
    return np.stack([x * cos + y * sin, -x * sin + y * cos], 1)


def compiler_settings() -> dict:
    """Point Qwen-Drive to a CUDA toolkit, because it compiles two operators when it is first used."""
    cuda = os.environ.get("QWENDRIVE_CUDA_HOME")
    if not cuda:
        return {}
    libraries = f"{cuda}/targets/x86_64-linux/lib"
    return {
        "CUDA_HOME": cuda,
        "PATH": f"{os.path.dirname(os.environ['QWENDRIVE_PYTHON'])}:{cuda}/bin:{os.environ['PATH']}",
        "CPATH": f"{cuda}/targets/x86_64-linux/include",
        "LIBRARY_PATH": libraries,
        "LD_LIBRARY_PATH": libraries,
    }
