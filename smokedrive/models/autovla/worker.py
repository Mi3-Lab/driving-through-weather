"""Loads AutoVLA (github.com/ucla-mobility/AutoVLA) and asks it for a trajectory.

Its licence does not allow others to pass on its code, so the prompt is read from your copy of the repository.
"""

import ast
import os
import random
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from models.action_tokenizer import ActionTokenizer  # from the AutoVLA repository
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from smokedrive.paths import required_setting

ROOT = Path(required_setting("AUTOVLA_ROOT"))
BASE_MODEL = ROOT / "Qwen2.5-VL-3B-Instruct"
CHECKPOINT = ROOT / "checkpoints/official/AutoVLA_PDMS_89.ckpt"
CODEBOOK = ROOT / "codebook_cache/agent_vocab.pkl"
FIRST_ACTION_TOKEN = 151665
ACTION_TOKENS = 10
VIDEO_PIXELS = 109760


def original_get_prompt() -> Callable:
    """Get AutoVLA.get_prompt from your copy of AutoVLA, without the packages it needs for training."""
    tree = ast.parse((ROOT / "models/autovla.py").read_text())
    method = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "get_prompt")
    names = {"os": os, "np": np, "process_vision_info": process_vision_info}
    exec(compile(ast.Module([method], []), "models/autovla.py", "exec"), names)
    return names["get_prompt"]


class Model:
    """AutoVLA with the weights released by its authors."""

    def __init__(self):
        """Load the base model and the released weights."""
        self.processor = AutoProcessor.from_pretrained(str(BASE_MODEL), local_files_only=True, use_fast=True)
        tokenizer = self.processor.tokenizer
        settings = {"tokens": {"action_start_id": FIRST_ACTION_TOKEN}, "codebook_cache_path": str(CODEBOOK)}
        self.actions = ActionTokenizer(tokenizer, settings)
        self.get_prompt = original_get_prompt()
        self.use_cot = True  # read by get_prompt, like video_conf
        self.video_conf = {"min_pixels": VIDEO_PIXELS, "max_pixels": VIDEO_PIXELS}
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(BASE_MODEL), dtype=torch.bfloat16, local_files_only=True
        ).to("cuda")
        self.model.resize_token_embeddings(len(tokenizer))
        self.model.load_state_dict(self.released_weights())
        self.model.eval()

    def released_weights(self) -> dict:
        """Read the checkpoint and rename its weights to fit the newer version of Transformers."""
        checkpoint = torch.load(str(CHECKPOINT), map_location="cpu", weights_only=True, mmap=True)["state_dict"]
        known, weights = set(self.model.state_dict()), {}
        for name, value in checkpoint.items():
            if not name.startswith("autovla.vlm."):
                continue
            name = name[len("autovla.vlm.") :]
            candidates = [name, f"model.{name}", name.replace("model.", "model.language_model.", 1)]
            weights[next(candidate for candidate in candidates if candidate in known)] = value
        return weights

    @torch.inference_mode()
    def plan(self, videos: list, speed: float, acceleration: float, instruction: str, seed: int) -> dict:
        """Ask the model for a trajectory."""
        inputs = self.prepare(videos, speed, acceleration, instruction)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        tensors = {name: value.to("cuda") for name, value in inputs.items() if isinstance(value, torch.Tensor)}
        output = self.model.generate(**tensors, max_length=2048, do_sample=True, temperature=0.01, top_k=0, top_p=1.0)
        answer = output[0, inputs["input_ids"].shape[1] :].cpu()
        if len(answer) and answer[-1] == self.processor.tokenizer.eos_token_id:
            answer = answer[:-1]

        actions = answer[answer >= FIRST_ACTION_TOKEN]
        result = {"trajectory": None, "text": self.processor.decode(answer[answer < FIRST_ACTION_TOKEN])}
        if len(actions) == ACTION_TOKENS:
            result["trajectory"] = self.actions.decode_token_ids_to_trajectory(actions)[0, 1:].cpu().numpy()
        return result

    def prepare(self, videos: list, speed: float, acceleration: float, instruction: str) -> dict:
        """Build the prompt with AutoVLA's own method."""
        cameras = ("front_camera", "front_left_camera", "front_right_camera")
        inputs = {
            "images": dict(zip(cameras, videos)),
            "sensor_data_path": None,
            "vehicle_velocity": speed,
            "vehicle_acceleration": acceleration,
            "driving_command": instruction,
        }
        return self.get_prompt(self, inputs)
