"""Loads SimLingo (github.com/RenzKa/simlingo).

SimLingo's agent (team_code/agent_simlingo.py) only runs inside CARLA. This file repeats what it does between the camera
image and the model, without the simulator. SimLingo is Copyright 2025 Katrin Renz, Chen Long, Elahe Arani and Oleg
Sinavski, Apache License 2.0, see docs/licenses/SimLingo.txt.
"""

import importlib.util
import os
import sys
from pathlib import Path

import cv2
import hydra
import numpy as np
import torch
from huggingface_hub import snapshot_download
from omegaconf import OmegaConf
from PIL import Image
from simlingo_training.utils.custom_types import DrivingInput, LanguageLabel
from simlingo_training.utils.internvl2_utils import build_transform, dynamic_preprocess
from team_code.simlingo_utils import get_camera_extrinsics, get_camera_intrinsics
from transformers import AutoConfig, AutoProcessor

CHECKPOINT = "simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt"
SPECIAL_TOKENS = [
    *("<WAYPOINTS>", "<WAYPOINTS_DIFF>", "<ORG_WAYPOINTS_DIFF>", "<ORG_WAYPOINTS>"),
    *("<WAYPOINT_LAST>", "<ROUTE>", "<ROUTE_DIFF>", "<TARGET_POINT>"),
]
TILES, TILE_SIZE = 2, 448


class Model:
    """SimLingo and its prompt."""

    def __init__(self):
        """Download the weights if needed and load the model."""
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        checkpoint = Path(download())
        config = OmegaConf.load(checkpoint.parents[2] / ".hydra" / "config.yaml")
        config.model.vision_model.use_global_img = config.data_module.use_global_img
        self.with_thumbnail = config.data_module.use_global_img

        base_model = config.model.vision_model.variant
        processor = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)
        self.tokenizer = processor.tokenizer if "tokenizer" in processor.__dict__ else processor
        self.tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
        self.tokenizer.padding_side = "left"
        base_model_folder = snapshot_download(base_model)
        self.conversation = load_module(Path(base_model_folder) / "conversation.py")

        torch.set_default_dtype(torch.bfloat16)
        self.model = hydra.utils.instantiate(
            config.model,
            cfg_data_module=config.data_module,
            processor=processor,
            cache_dir=base_model_folder,
            _recursive_=False,
        ).to("cuda")
        torch.set_default_dtype(torch.float32)
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        self.model.eval()

        base = AutoConfig.from_pretrained(base_model, trust_remote_code=True)
        image_size = base.force_image_size or base.vision_config.image_size
        self.tokens_per_tile = int((image_size // base.vision_config.patch_size) ** 2 * base.downsample_ratio**2)

    @torch.inference_mode()
    def plan(self, image: np.ndarray, speed: float, target_points: np.ndarray) -> dict:
        """Ask the model for a path and waypoints."""
        prompt = self.prompt(round(speed, 1), target_points)
        tiles = self.tiles(image)
        inputs = DrivingInput(
            camera_images=tiles.to("cuda").bfloat16(),
            image_sizes=None,
            camera_intrinsics=get_camera_intrinsics(TILE_SIZE, TILE_SIZE, 110).view(1, 3, 3).float().to("cuda"),
            camera_extrinsics=get_camera_extrinsics().view(1, 4, 4).float().to("cuda"),
            vehicle_speed=torch.tensor([[round(speed, 1)]], dtype=torch.float32, device="cuda"),
            target_point=torch.from_numpy(target_points[:1]).float().to("cuda"),
            prompt=prompt,
            prompt_inference=prompt,
        )
        waypoints, path, comment = self.model(inputs)
        return {
            "waypoints": waypoints[0].float().cpu().numpy().astype(float),
            "path": path[0].float().cpu().numpy().astype(float),
            "comment": comment[0] if comment else "",
        }

    def tiles(self, image: np.ndarray) -> torch.Tensor:
        """Cut the image into tiles, after adding JPEG artefacts and removing the bonnet as in training."""
        _, jpeg = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        image = cv2.cvtColor(cv2.imdecode(jpeg, cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
        image = image[: int(len(image) - (len(image) * 4.8) // 16)]
        tiles = dynamic_preprocess(
            Image.fromarray(image), image_size=TILE_SIZE, use_thumbnail=self.with_thumbnail, max_num=TILES
        )
        transform = build_transform(input_size=TILE_SIZE)
        return torch.stack([transform(tile) for tile in tiles])[None, None]

    def prompt(self, speed: float, target_points: np.ndarray) -> LanguageLabel:
        """Write the prompt in the format SimLingo was trained with."""
        question = (
            f"Current speed: {speed} m/s. Target waypoint: <TARGET_POINT><TARGET_POINT>. What should the ego do next?"
        )
        template = self.conversation.get_conv_template("internlm2-chat")
        template.append_message(template.roles[0], "<image>\n" + question)
        template.append_message(template.roles[1], None)
        system_prompt = template.system_template.replace("{system_message}", template.system_message) + template.sep
        text = template.get_prompt().replace(system_prompt, "")
        text = text.replace("<image>", "<img>" + "<IMG_CONTEXT>" * self.tokens_per_tile * TILES + "</img>", 1)

        tokens = self.tokenizer([text], padding=True, return_tensors="pt", add_special_tokens=False)["input_ids"]
        valid = (tokens != self.tokenizer.pad_token_id).to("cuda")
        return LanguageLabel(
            phrase_ids=tokens.to("cuda"),
            phrase_valid=valid,
            phrase_mask=valid,
            placeholder_values=[{self.tokenizer.convert_tokens_to_ids("<TARGET_POINT>"): target_points}],
            language_string=[text],
            loss_masking=None,
        )


def download() -> str:
    """Get the weights from Hugging Face, or from the cache if they are already there."""
    folder = snapshot_download("RenzKa/simlingo", allow_patterns=["simlingo/.hydra/*", CHECKPOINT])
    return os.path.join(folder, CHECKPOINT)


def load_module(path: Path):
    """Import a single Python file that comes with the weights of the base model."""
    spec = importlib.util.spec_from_file_location("get_conv_template", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["get_conv_template"] = module
    spec.loader.exec_module(module)
    return module
