"""Loads Qwen-Drive with the package that comes with its weights."""

import os

import numpy as np
import torch
from qwen_drive import CameraFrame, DrivingScene, QwenDriveForPlanning

from smokedrive.paths import required_setting

VIEWS = ("<FRONT VIEW>", "<FRONT LEFT VIEW>", "<FRONT RIGHT VIEW>")
DIRECTIONS = {"left": 1, "straight": 0, "right": 2}


class Model:
    """Qwen-Drive, loaded with its own package."""

    def __init__(self):
        """Load the model and its planner."""
        weights = required_setting("QWENDRIVE_WEIGHTS")
        self.model = QwenDriveForPlanning.from_pretrained(
            weights,
            planner=os.path.join(weights, "planner-rl"),
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        )
        self.model.to("cuda").eval()

    def plan(
        self,
        images: list,
        history: np.ndarray,
        velocity: np.ndarray,
        acceleration: np.ndarray,
        direction: str,
        seed: int,
    ) -> dict:
        """Ask the model for a trajectory."""
        scene = DrivingScene(
            views={view: [CameraFrame(file) for file in files] for view, files in zip(VIEWS, images)},
            history=history,
            history_velocity=velocity,
            history_acceleration=acceleration,
            ego_velocity=velocity[-1],
            ego_acceleration=acceleration[-1],
            driving_command=[float(direction == side) for side in ("left", "straight", "right")] + [0.0],
            nav_command=DIRECTIONS[direction],
        )
        inputs = self.model.processor(scene, with_reasoning=True, device="cpu")
        output = self.model.plan_from_inputs(inputs, mode="reasoning_planning", num_samples=1, seed=seed)
        return {"trajectory": np.asarray(output.trajectories[0], float), "reasoning": output.reasoning or ""}
