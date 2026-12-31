"""comma.ai's openpilot (driving model of version 0.11.2). It gets no navigation and does not explain its plans.

Input: every image of a narrow and a wide front camera. Output: where the camera will be in the next 10 s.
"""

import os

import numpy as np

from smokedrive.config import STEP, RunConfig
from smokedrive.drivers.policy import Observation, Plan, Policy, turned_by
from smokedrive.drivers.trajectories import with_height
from smokedrive.drivers.worker import ModelProcess
from smokedrive.paths import required_setting
from smokedrive.rig import load_rig
from smokedrive.scenes.base import Scene

PLAN_STEPS = 64


class Openpilot(Policy):
    """Connects openpilot to the simulation."""

    cameras = ["COMMA_ROAD", "COMMA_WIDE"]
    image_history = 18  # all images from before the first plan, to fill the model's memory

    def __init__(self):
        """Start the model in its own environment."""
        source = os.path.join(required_setting("OPENPILOT_ROOT"), "src_v0.11.2")
        self.model = ModelProcess("smokedrive.models.openpilot.worker", required_setting("OPENPILOT_PYTHON"), [source])

    def start(self, config: RunConfig, scene: Scene):
        """Tell the model about the cameras and clear its memory."""
        rig = load_rig()
        self.model.start(road_intrinsics=intrinsics(rig["COMMA_ROAD"]), wide_intrinsics=intrinsics(rig["COMMA_WIDE"]))
        self.camera_x = rig["COMMA_ROAD"]["T_sensor_rig"][0][3]
        self.last_seen = -1

    def plan(self, observation: Observation) -> Plan:
        """Show the model all new images and read its prediction."""
        road, wide = observation.images["COMMA_ROAD"], observation.images["COMMA_WIDE"]
        for (timestamp, road_image), (_, wide_image) in zip(road, wide):
            if timestamp > self.last_seen:
                self.model.see(road=road_image, wide=wide_image)
                self.last_seen = timestamp
        prediction = self.model.predict()
        positions, yaw = rear_axle_plan(prediction["times"], prediction["positions"], prediction["yaw"], self.camera_x)
        return Plan(with_height(positions), turned_by(yaw), raw=prediction["positions"])

    def close(self):
        """Stop the model."""
        self.model.close()


def intrinsics(camera: dict) -> np.ndarray:
    """Make the 3x3 camera matrix."""
    return np.array([[camera["fx"], 0.0, camera["cx"]], [0.0, camera["fy"], camera["cy"]], [0.0, 0.0, 1.0]])


def rear_axle_plan(
    times: np.ndarray, positions: np.ndarray, yaw: np.ndarray, camera_x: float
) -> tuple[np.ndarray, np.ndarray]:
    """Convert openpilot's prediction for its camera, with y and yaw to the right, into a plan for the rear axle."""
    t = np.arange(1, PLAN_STEPS + 1) * STEP
    x, y = (np.interp(t, times, positions[:, k] - positions[0, k]) for k in (0, 1))
    yaw = np.interp(t, times, -yaw)
    return np.stack([camera_x + x - camera_x * np.cos(yaw), -y - camera_x * np.sin(yaw)], 1), yaw
