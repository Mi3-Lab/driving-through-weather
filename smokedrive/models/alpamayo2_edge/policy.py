"""NVIDIA Alpamayo 2 Edge.

NVIDIA's code fixes the inputs: six cameras, the front ones with images from the last 2 s, the others from the last
1 s, and 20 past poses. So the first plan is made at 2.0 s.
"""

import numpy as np
from alpasim_driver.models.alpamayo_base import build_ego_history

from smokedrive.config import SURROUND_FRONT
from smokedrive.drivers.controller import pose_at
from smokedrive.drivers.navigation import SHARP_BEND, instruction
from smokedrive.drivers.policy import Observation, Plan, Policy
from smokedrive.drivers.registry import SURROUND_REAR
from smokedrive.drivers.worker import ModelProcess
from smokedrive.paths import required_setting

# NVIDIA's camera numbers, and the images used of each camera, in steps of 0.1 s before now
FRONT, OTHER = (20, 10, 5, 1, 0), (10, 1, 0)
CAMERAS = {
    "camera_cross_left_120fov": (0, OTHER),
    "camera_front_wide_120fov": (1, FRONT),
    "camera_cross_right_120fov": (2, OTHER),
    "camera_rear_left_70fov": (3, OTHER),
    "camera_rear_right_70fov": (5, OTHER),
    "camera_front_tele_30fov": (6, FRONT),
}


class Alpamayo2Edge(Policy):
    """Connects Alpamayo 2 Edge to the simulation."""

    cameras = [*SURROUND_FRONT, *SURROUND_REAR]
    image_history = 21

    def __init__(self):
        """Start the model in its own environment."""
        self.model = ModelProcess("smokedrive.models.alpamayo2_edge.worker", required_setting("ALPAMAYO2_EDGE_PYTHON"))

    def plan(self, observation: Observation) -> Plan:
        """Collect the images and past poses the model wants, and ask it for a trajectory."""
        images, numbers, timestamps = [], [], []
        for name, (number, ages) in CAMERAS.items():
            for age in ages:
                timestamp, image = observation.images[name][-1 - age]
                images.append(image)
                numbers.append(number)
                timestamps.append(timestamp)
        poses = [pose_at(int(p[0]), p[1:4], p[4:8]) for p in observation.poses]
        past_positions, past_rotations, _ = build_ego_history(poses, poses[-1].timestamp_us, 20, 0.1)
        result = self.model.plan(
            images=np.stack(images),
            camera_numbers=np.array(numbers),
            timestamps=np.array(timestamps),
            past_positions=past_positions.numpy().reshape(1, 20, 3),
            past_rotations=past_rotations.numpy().reshape(1, 20, 3, 3),
            instruction=instruction(observation, SHARP_BEND),
            seed=observation.seed,
        )
        return Plan(result["positions"].astype(float), result["rotations"].astype(float), result["reasoning"])

    def close(self):
        """Stop the model."""
        self.model.close()
