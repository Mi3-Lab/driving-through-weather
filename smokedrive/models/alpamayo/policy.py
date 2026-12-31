"""NVIDIA Alpamayo 1.5 (10B), run through AlpaSim's own wrapper.

Input: the last four images (10 Hz) of the four front cameras, 1.6 s of past poses and, on roads with junctions, a
sentence like "Turn left in 20m". Output: its reasoning in words and a pose every 0.1 s for 6.4 s.
"""

import os

import torch
from alpasim_driver.models import Alpamayo15Model
from alpasim_driver.models.base import DriveCommand, PredictionInput

from smokedrive.config import RunConfig
from smokedrive.drivers.controller import pose_at
from smokedrive.drivers.navigation import SHARP_BEND, instruction
from smokedrive.drivers.policy import Observation, Plan, Policy
from smokedrive.scenes.base import Scene


class GuidedModel(Alpamayo15Model):
    """AlpaSim's wrapper, but with our own navigation instruction."""

    instruction: str | None = None

    def _create_chat_message(self, image_frames: torch.Tensor, nav_text: str | None) -> list[dict]:
        """Write the prompt with the current instruction."""
        return super()._create_chat_message(image_frames, self.instruction)


class Alpamayo(Policy):
    """Connects Alpamayo 1.5 to the simulation."""

    def __init__(self):
        """Load the model."""
        self.model = GuidedModel(
            checkpoint_path=os.environ.get("ALPAMAYO_WEIGHTS", "nvidia/Alpamayo-1.5-10B"),
            device=torch.device("cuda"),
            camera_ids=self.cameras,
            context_length=self.image_history,
            num_traj_samples=1,
            top_p=0.98,
            temperature=0.6,
        )

    def start(self, config: RunConfig, scene: Scene):
        """Check whether the car has to be told where to turn."""
        self.has_junctions = bool(scene.road.junctions)

    def plan(self, observation: Observation) -> Plan:
        """Ask Alpamayo for a trajectory."""
        self.model.instruction = instruction(observation, SHARP_BEND) if self.has_junctions else None
        torch.manual_seed(observation.seed)
        prediction = self.model.predict(
            PredictionInput(
                camera_images=observation.images,
                command=DriveCommand.UNKNOWN,
                speed=observation.speed,
                acceleration=0.0,
                ego_pose_history=[pose_at(int(p[0]), p[1:4], p[4:8]) for p in observation.poses],
                inference_seed=observation.seed,
                previous_plan=None,
                route=None,
            )
        )
        return Plan(
            prediction.selected_positions,
            prediction.selected_rotations,
            reasoning=prediction.reasoning_text or "",
        )
