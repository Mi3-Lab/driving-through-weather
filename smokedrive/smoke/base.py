"""What the smoke of every kind of road offers to the driver process."""

import numpy as np
import torch

from smokedrive.smoke.field import SmokeField
from smokedrive.smoke.look import SmokeLook


class Smoke:
    """The smoke of one run: in each step call `update` once, then `compose` for each camera.

    field    the density of the smoke, which also says how much of each road user can be seen
    look     draws the field into an image
    """

    field: SmokeField
    look: SmokeLook

    def update(self, t: float, car: dict) -> float:
        """Move the smoke to a new moment and get the share of sunlight that reaches the car."""
        raise NotImplementedError

    def sun_spread(self, t: float, car: dict) -> float:
        """Get how much the smoke widens the sun, 0..1."""
        raise NotImplementedError

    def compose(
        self,
        rgb: np.ndarray,
        distance: np.ndarray,
        dirs: torch.Tensor,
        origin: np.ndarray,
        t: float,
        sun_dir: np.ndarray | None = None,
    ) -> torch.Tensor:
        """Add the smoke to a clean image, see the compose method of `look`."""
        return self.look.compose(rgb, distance, dirs, origin, t, sun_dir)
