"""Loads Alpamayo 2 Edge and samples trajectories with NVIDIA's own code (github.com/NVlabs/alpamayo2-edge).

All settings are the defaults of NVIDIA's command line tool; only the seed is ours.
"""

import numpy as np
import torch
from alpamayo2_edge import helper
from alpamayo2_edge.checkpoint import load_model
from alpamayo2_edge.inference import predict, validate_predictions
from alpamayo2_edge.sample import CAMERA_PIXEL_BOUNDS

from smokedrive.paths import required_setting

SAMPLING = {
    "top_p": 0.98,
    "top_k": None,
    "temperature": 0.6,
    "num_traj_sets": 1,
    "num_traj_samples": 1,
    "max_generation_length": 256,
    "diffusion_kwargs": {"inference_step": 10},
}


class Model:
    """Alpamayo 2 Edge, loaded with NVIDIA's code."""

    def __init__(self):
        """Load the weights."""
        weights = required_setting("ALPAMAYO2_EDGE_WEIGHTS")
        self.model, _ = load_model(weights, device="cuda", dtype="bfloat16", attn_implementation="sdpa")
        # NVIDIA's helper reads the processor from disk in every call; keep it instead
        processor = helper.get_processor(self.model.tokenizer, self.model.config)
        helper.get_processor = lambda tokenizer, config: processor

    def plan(
        self,
        images: np.ndarray,
        camera_numbers: np.ndarray,
        timestamps: np.ndarray,
        past_positions: np.ndarray,
        past_rotations: np.ndarray,
        instruction: str,
        seed: int,
    ) -> dict:
        """Sample one trajectory."""
        sample = {
            "image_frames": torch.from_numpy(images).permute(0, 3, 1, 2).unsqueeze(1).contiguous(),
            "camera_indices": torch.from_numpy(camera_numbers),
            "absolute_timestamps": torch.from_numpy(timestamps),
            "ego_history_xyz": torch.from_numpy(past_positions).float(),
            "ego_history_rot": torch.from_numpy(past_rotations).float(),
            "nav_text": [instruction],
            "camera_pixel_bounds": dict(CAMERA_PIXEL_BOUNDS),
            "history_num_steps": past_positions.shape[1],
        }
        inputs = helper.prepare_model_inputs(sample, self.model.config, self.model.tokenizer)
        inputs = helper.to_device(inputs, device="cuda")
        positions, rotations, texts = predict(self.model, inputs, {**SAMPLING, "seed": seed}, "cuda")
        validate_predictions(positions, rotations, 1, 1)
        return {
            "positions": positions[0, 0, 0].float().cpu().numpy(),
            "rotations": rotations[0, 0, 0].float().cpu().numpy(),
            "reasoning": str(np.asarray(texts["cot"], dtype=object).reshape(-1)[0]) if "cot" in texts else "",
        }
