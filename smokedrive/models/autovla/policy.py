"""AutoVLA (Qwen2.5-VL-3B, the released NAVSIM checkpoint).

Input: 2 Hz video of three nuPlan cameras, speed, acceleration and a driving instruction. Output: a pose every 0.5 s
for 5 s.
"""

import os

import numpy as np

from smokedrive.config import RunConfig
from smokedrive.drivers.navigation import direction
from smokedrive.drivers.policy import Observation, Plan, Policy, turned_by
from smokedrive.drivers.trajectories import limit_braking, resample, with_height
from smokedrive.drivers.worker import ModelProcess
from smokedrive.models.image_files import ImageFiles
from smokedrive.paths import required_setting
from smokedrive.scenes.base import Scene

VIDEO = (15, 10, 5, 0)  # ages of the four images, in steps of 0.1 s
INSTRUCTIONS = {"left": "TURN LEFT", "straight": "KEEP FORWARD", "right": "TURN RIGHT"}
ATTEMPTS = 3  # the model sometimes answers with too few action tokens


class AutoVLA(Policy):
    """Connects AutoVLA to the simulation."""

    cameras = ["CAM_F0", "CAM_L0", "CAM_R0"]
    image_history = 16

    def __init__(self):
        """Start the model in its own environment."""
        root = required_setting("AUTOVLA_ROOT")
        paths = [root, *filter(None, [os.environ.get("AUTOVLA_PACKAGES")])]
        self.model = ModelProcess("smokedrive.models.autovla.worker", required_setting("AUTOVLA_PYTHON"), paths)

    def start(self, config: RunConfig, scene: Scene):
        """Get ready for a new run."""
        self.files = ImageFiles(config.path("model_images"))
        self.last_plan = None

    def plan(self, observation: Observation) -> Plan:
        """Ask AutoVLA for a trajectory, or go on with the previous plan if it keeps giving invalid answers."""
        side = direction(observation)
        videos = self.files.paths(observation.images, VIDEO)
        acceleration = acceleration_from(observation.poses)
        for attempt in range(ATTEMPTS):
            result = self.model.plan(
                videos=[videos[camera] for camera in self.cameras],
                speed=observation.speed,
                acceleration=acceleration,
                instruction=INSTRUCTIONS[side],
                seed=observation.seed + 7919 * attempt,  # another answer in each attempt
            )
            if result["trajectory"] is not None:
                break
        else:
            return self.continue_last_plan(observation)

        positions, yaw = resample(result["trajectory"], spacing=0.5)
        positions, yaw = limit_braking(positions, yaw, observation.speed)
        self.last_plan = (observation.step, observation.to_world(positions), observation.yaw + yaw)
        return Plan(with_height(positions), turned_by(yaw), result["text"], raw=result["trajectory"])

    def continue_last_plan(self, observation: Observation) -> Plan:
        """Take what is left of the previous plan, seen from where the car is now."""
        if self.last_plan is None:
            raise RuntimeError("AutoVLA gave no valid answer in its first step")
        step, positions, yaw = self.last_plan
        age = observation.step - step
        if len(positions) - age < 21:
            raise RuntimeError("AutoVLA gave no valid answer for several seconds")
        positions = observation.to_car(positions[age:])
        return Plan(with_height(positions), turned_by(yaw[age:] - observation.yaw), "(no valid answer, previous plan)")

    def close(self):
        """Stop the model."""
        self.model.close()


def acceleration_from(poses: list) -> float:
    """Estimate the size of the acceleration, without sign, from the mean velocities in the last two half seconds."""
    positions = np.array([pose[1:3] for pose in poses], float)
    velocity, before = (positions[-1] - positions[-6]) / 0.5, (positions[-6] - positions[-11]) / 0.5
    return float(np.linalg.norm(velocity - before) / 0.5)
