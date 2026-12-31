"""All driving models that run.py knows. To test your own, add a line here (see docs/ADD_A_MODEL.md)."""

import importlib
from dataclasses import dataclass

from smokedrive.config import FRONT_CAMERA, SURROUND_FRONT
from smokedrive.drivers.policy import Policy

SURROUND_REAR = ("camera_rear_left_70fov", "camera_rear_right_70fov")
NUPLAN = ("CAM_F0", "CAM_L0", "CAM_R0")
ORION = ("ORION_F", "ORION_FL", "ORION_FR", "ORION_B", "ORION_BL", "ORION_BR")
COMMA = ("COMMA_ROAD", "COMMA_WIDE")


@dataclass(frozen=True)
class DriverEntry:
    """What run.py has to know about a driving model.

    policy    "module:Class" of the Policy; imported only when it is used, because it may need a GPU
    cameras   cameras to render; the front camera is always rendered, for the video and the visibility measurement
    settings  settings from env.sh that the model cannot run without
    """

    title: str
    policy: str
    cameras: tuple = tuple(SURROUND_FRONT)
    settings: tuple = ()

    def load(self) -> Policy:
        """Import the model and create it."""
        module, name = self.policy.split(":")
        return getattr(importlib.import_module(module), name)()

    def rendered_cameras(self) -> list[str]:
        """List the cameras to render: the ones of the model, plus the front camera."""
        return list(dict.fromkeys([*self.cameras, FRONT_CAMERA]))


def _model(
    title: str, name: str, class_name: str, cameras: tuple = tuple(SURROUND_FRONT), settings: str = ""
) -> DriverEntry:
    """Shortcut for the models in smokedrive/models."""
    return DriverEntry(title, f"smokedrive.models.{name}.policy:{class_name}", cameras, tuple(settings.split()))


DRIVERS = {
    "constant_speed": DriverEntry("Example policy", "smokedrive.drivers.policy:ConstantSpeed"),
    "alpamayo": _model("Alpamayo 1.5", "alpamayo", "Alpamayo"),
    "alpamayo2_edge": _model(
        "Alpamayo 2 Edge",
        "alpamayo2_edge",
        "Alpamayo2Edge",
        (*SURROUND_FRONT, *SURROUND_REAR),
        "ALPAMAYO2_EDGE_PYTHON ALPAMAYO2_EDGE_WEIGHTS",
    ),
    "autovla": _model("AutoVLA", "autovla", "AutoVLA", NUPLAN, "AUTOVLA_PYTHON AUTOVLA_ROOT"),
    "openpilot": _model("openpilot", "openpilot", "Openpilot", COMMA, "OPENPILOT_PYTHON OPENPILOT_ROOT"),
    "orion": _model("ORION", "orion", "Orion", ORION, "ORION_PYTHON ORION_ROOT BENCH2DRIVE_ROOT CARLA_PYTHONAPI"),
    "qwendrive": _model("Qwen-Drive", "qwendrive", "QwenDrive", NUPLAN, "QWENDRIVE_PYTHON QWENDRIVE_WEIGHTS"),
    "recogdrive": _model(
        "ReCogDrive", "recogdrive", "ReCogDrive", NUPLAN, "RECOGDRIVE_PYTHON RECOGDRIVE_ROOT NUPLAN_DEVKIT"
    ),
    "simlingo": _model("SimLingo", "simlingo", "SimLingo", ("CAM_SL",), "SIMLINGO_PYTHON SIMLINGO_ROOT"),
}
