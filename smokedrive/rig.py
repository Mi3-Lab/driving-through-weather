"""Calibrated cameras of the car.

Every camera has `T_sensor_rig`, its pose on the car. Camera frame: x right, y down, z forward (OpenCV). Car frame
("rig"): x forward, y left, z up, with the origin on the ground below the middle of the rear axle.
"""

import json

import numpy as np

from smokedrive.paths import DATA


def load_rig() -> dict:
    """Load the calibrations of all cameras in data/rigs."""
    rig = {}
    for path in sorted((DATA / "rigs").glob("*.json")):
        rig.update(json.loads(path.read_text()))
    return rig


def pixel_rays(camera: dict, width: int, height: int) -> np.ndarray:
    """Get the direction in which each pixel looks, as unit vectors in the camera frame."""
    full_width, full_height = camera["resolution"]
    u, v = np.meshgrid((np.arange(width) + 0.5) * full_width / width, (np.arange(height) + 0.5) * full_height / height)
    if camera.get("model") == "pinhole":
        rays = np.stack([(u - camera["cx"]) / camera["fx"], (v - camera["cy"]) / camera["fy"], np.ones_like(u)], -1)
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        return rays.astype(np.float32)
    # f-theta lens: the angle to the optical axis is a polynomial of the pixel distance to the centre
    dx, dy = u - camera["principal_point"][0], v - camera["principal_point"][1]
    r = np.hypot(dx, dy)
    theta = np.polynomial.polynomial.polyval(r, camera["pixeldist_to_angle_poly"])
    scale = np.sin(theta) / np.maximum(r, 1e-9)
    return np.stack([dx * scale, dy * scale, np.cos(theta)], -1).astype(np.float32)
