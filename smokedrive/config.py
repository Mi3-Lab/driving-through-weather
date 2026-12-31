"""Settings of one run. The launcher writes them to run.json, which both processes read."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

STEP = 0.1  # seconds between two frames, plans and simulation steps

SURROUND_FRONT = [
    "camera_cross_left_120fov",
    "camera_front_wide_120fov",
    "camera_cross_right_120fov",
    "camera_front_tele_30fov",
]
FRONT_CAMERA = "camera_front_wide_120fov"  # reference camera for the visibility measurements and the video

# An object can be seen until only this share of its light arrives (Koschmieder). It defines all visibilities.
VISIBLE_SHARE = 0.02
MAX_DIMMING = 0.97  # share of the sunlight that thick smoke high above the road takes away


@dataclass
class RunConfig:
    """Everything that defines one run.

    scene        name of the scene, e.g. "002_straight_stalled_car"
    condition    "clear", "smoke" (the scene's own smoke), one of the levels in smoke/levels.py, or in a weather scene
                 one of the conditions in weather/conditions.py
    driver       a model from drivers/registry.py or a scripted driver from sim/scripted_drivers.py
    look         "paper" or "dataset", see smoke/mountain_smoke.py; only mountain scenes have "paper"
    controller   what follows the plans of a model: "mpc" (AlpaSim's controller and vehicle model, as in the paper) or
                 "bicycle" (built in, for tests without AlpaSim)
    """

    run_dir: str
    scene: str
    condition: str = "clear"
    driver: str = "prudent"
    seed: int = 0
    look: str = "dataset"
    controller: str = "mpc"
    duration: float = 45.0
    cameras: list = field(default_factory=lambda: list(SURROUND_FRONT))
    video_cameras: list = field(default_factory=lambda: [FRONT_CAMERA])
    width: int = 1920
    height: int = 1080

    def path(self, name: str) -> Path:
        """Get the path of a file in the run folder."""
        return Path(self.run_dir) / name

    def save(self):
        """Write the settings to run.json in the run folder."""
        self.path("run.json").write_text(json.dumps(asdict(self), indent=1) + "\n")

    @classmethod
    def load(cls, run_dir: str) -> "RunConfig":
        """Read the settings back from run.json."""
        return cls(**json.loads((Path(run_dir) / "run.json").read_text()))
