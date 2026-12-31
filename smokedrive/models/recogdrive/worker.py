"""Loads ReCogDrive's NAVSIM agent (github.com/xiaomi-research/recogdrive) with the settings of its 2B evaluation."""

import collections
import typing
from pathlib import Path

import numpy as np
import torch
from navsim.agents.recogdrive.recogdrive_agent import ReCogDriveAgent
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.dictconfig import DictConfig
from omegaconf.listconfig import ListConfig
from omegaconf.nodes import AnyNode

from smokedrive.paths import required_setting

WEIGHTS = Path(required_setting("RECOGDRIVE_ROOT")) / "weights"
PLANNER = WEIGHTS / "ReCogDrive-2B-RL" / "ReCogDrive_Diffusion_Planner_2B_RL.ckpt"
DIRECTIONS = {"left": 0, "straight": 1, "right": 2}
# Classes in the planner checkpoint that torch has to be allowed to load
CHECKPOINT_CLASSES = [
    *(typing.Any, collections.defaultdict, collections.OrderedDict, list, dict, int),
    *(ListConfig, DictConfig, ContainerMetadata, Metadata, AnyNode),
]


class Model:
    """ReCogDrive's agent for NAVSIM."""

    def __init__(self):
        """Load the model with the settings of its 2B evaluation."""
        self.agent = ReCogDriveAgent(
            trajectory_sampling=TrajectorySampling(time_horizon=4, interval_length=0.5),
            vlm_path=str(WEIGHTS / "ReCogDrive-VLM-2B"),
            checkpoint_path=str(PLANNER),
            cam_type="single",
            vlm_type="internvl",
            dit_type="small",
            sampling_method="ddim",
            cache_mode=False,
            cache_hidden_state=False,
            grpo=False,
            vlm_size="small",
        )
        with torch.serialization.safe_globals(CHECKPOINT_CLASSES):
            self.agent.initialize()
            self.check_planner_weights()
        self.agent.eval()

    def check_planner_weights(self):
        """Make sure the planner weights were loaded, because the agent silently skips weights that do not fit."""
        checkpoint = torch.load(PLANNER, map_location="cpu")["state_dict"]
        checkpoint = {name.removeprefix("agent."): value for name, value in checkpoint.items()}
        for name, value in self.agent.state_dict().items():
            if name.startswith("action_head.") and not torch.equal(checkpoint[name].to(value.dtype), value.cpu()):
                raise RuntimeError(f"planner weights were not loaded: {name}")

    @torch.no_grad()
    def plan(
        self,
        image: str,
        history: np.ndarray,
        velocity: np.ndarray,
        acceleration: np.ndarray,
        direction: str,
        seed: int,
    ) -> dict:
        """Ask the model for a trajectory."""
        command = torch.zeros(4)
        command[DIRECTIONS[direction]] = 1.0
        motion = torch.tensor(np.concatenate([velocity, acceleration]), dtype=torch.float32)
        features = {
            "history_trajectory": torch.tensor(history, dtype=torch.float32)[None],
            "high_command_one_hot": command[None],
            "status_feature": torch.cat([command, motion])[None],
            "image_path_tensor": torch.tensor([ord(character) for character in image])[None],
        }
        torch.manual_seed(seed)
        trajectory = self.agent.forward(features)["pred_traj"].float().cpu().squeeze(0).numpy()
        return {"trajectory": trajectory.astype(float)}
