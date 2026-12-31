"""Runs openpilot's driving model (github.com/commaai/openpilot, tag v0.11.2) with onnxruntime on the CPU.

openpilot itself prepares its images with tinygrad; the functions below do the same with numpy. They follow openpilot's
code, Copyright (c) 2018, Comma.ai, Inc., MIT License, see docs/licenses/openpilot.txt.
"""

import base64
import pickle
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
from openpilot.common.transformations.model import get_warp_matrix
from openpilot.selfdrive.modeld.constants import ModelConstants, Plan
from openpilot.selfdrive.modeld.parse_model_outputs import Parser

from smokedrive.paths import required_setting

MODEL = Path(required_setting("OPENPILOT_ROOT")) / "models_v0.11.2" / "driving_supercombo.onnx"
THREADS = 8
INPUT_WIDTH, INPUT_HEIGHT = 512, 256
# The model runs at 20 Hz and compares images that are 0.2 s apart. We have 10 images per second and show each one
# twice, so that this distance stays the same.
RUNS_PER_IMAGE = 2
RIGHT_HAND_TRAFFIC = (1.0, 0.0)
# Seconds between the image and the reaction of the car: steering, then acceleration. Typical values of openpilot.
DELAYS = (0.1 + 0.2 + 0.05 + 0.025, 0.15 + 0.3 + 0.05 + 0.025)


class Model:
    """openpilot's driving model, running on the CPU."""

    def __init__(self):
        """Load the model."""
        description = onnx.load(MODEL, load_external_data=False)
        metadata = {entry.key: entry.value for entry in description.metadata_props}
        self.output_slices = pickle.loads(base64.b64decode(metadata["output_slices"]))
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = THREADS
        self.session = onnxruntime.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])
        self.output_names = [output.name for output in self.session.get_outputs()]
        types = {"tensor(uint8)": np.uint8, "tensor(float16)": np.float16, "tensor(float)": np.float32}
        self.empty_inputs = {i.name: np.zeros(i.shape, types[i.type]) for i in self.session.get_inputs()}
        self.parser = Parser()

    def start(self, road_intrinsics: np.ndarray, wide_intrinsics: np.ndarray):
        """Get ready for a new drive with an empty memory."""
        level = np.zeros(3, np.float32)
        self.road_warp = get_warp_matrix(level, road_intrinsics, False).astype(np.float32)
        self.wide_warp = get_warp_matrix(level, wide_intrinsics, True).astype(np.float32)
        self.inputs = {name: value.copy() for name, value in self.empty_inputs.items()}
        self.inputs["traffic_convention"][0] = RIGHT_HAND_TRAFFIC
        self.inputs["action_t"][0] = DELAYS

    def see(self, road: np.ndarray, wide: np.ndarray):
        """Show the model one pair of images."""
        self.inputs["new_img"] = np.stack([model_image(road, self.road_warp), model_image(wide, self.wide_warp)])
        for _ in range(RUNS_PER_IMAGE):
            outputs = dict(zip(self.output_names, self.session.run(None, self.inputs)))
            for name in self.inputs:
                if name.startswith("state_"):
                    self.inputs[name] = outputs[f"next_{name}"]
        self.output = np.asarray(outputs["outputs"][0], np.float32)

    def predict(self) -> dict:
        """Read the plan from the latest output."""
        output = {name: self.output[None, part].copy() for name, part in self.output_slices.items()}
        plan = self.parser.parse_outputs(output)["plan"][0].astype(float)
        return {
            "times": np.array(ModelConstants.T_IDXS),
            "positions": plan[:, Plan.POSITION],
            "yaw": plan[:, Plan.T_FROM_CURRENT_EULER][:, 2],
        }


def model_image(rgb: np.ndarray, warp: np.ndarray) -> np.ndarray:
    """Cut out the part of the image that the model looks at."""
    y, u, v = rgb_to_yuv420(rgb)
    warp_half = warp * np.array([[1.0, 1.0, 0.5], [1.0, 1.0, 0.5], [2.0, 2.0, 1.0]], np.float32)
    y = warp_image(y, warp, INPUT_WIDTH, INPUT_HEIGHT)
    u = warp_image(u, warp_half, INPUT_WIDTH // 2, INPUT_HEIGHT // 2)
    v = warp_image(v, warp_half, INPUT_WIDTH // 2, INPUT_HEIGHT // 2)
    return np.stack([y[0::2, 0::2], y[1::2, 0::2], y[0::2, 1::2], y[1::2, 1::2], u, v])


def rgb_to_yuv420(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert to YUV with BT.601 in integers, as in openpilot's tools/sim/lib/camerad.py."""
    r, g, b = (rgb[..., k].astype(np.int32) for k in range(3))
    y = np.clip(((b * 13 + g * 65 + r * 33 + 64) >> 7) + 16, 0, 255).astype(np.uint8)
    r, g, b = ((c[0::2, 0::2] + c[0::2, 1::2] + c[1::2, 0::2] + c[1::2, 1::2] + 2) >> 2 for c in (r, g, b))
    u = np.clip((b * 56 - g * 37 - r * 19 + 0x8080) >> 8, 0, 255).astype(np.uint8)
    v = np.clip((r * 56 - g * 47 - b * 9 + 0x8080) >> 8, 0, 255).astype(np.uint8)
    return y, u, v


def warp_image(image: np.ndarray, matrix: np.ndarray, width: int, height: int) -> np.ndarray:
    """Warp an image by taking the nearest pixel, as in openpilot's compile_warp.py."""
    x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    u, v, w = (row[0] * x + row[1] * y + row[2] for row in matrix)
    column = np.clip(np.round(u / w), 0, image.shape[1] - 1).astype(np.int64)
    row = np.clip(np.round(v / w), 0, image.shape[0] - 1).astype(np.int64)
    return image[row, column]
