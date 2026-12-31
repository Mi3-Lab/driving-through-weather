"""Draws the smoke into a rendered camera image.

The simulator delivers a clean image and the exact distance of every pixel. For each pixel the smoke field is marched
along the viewing ray; the surface is dimmed by the transmission and the light scattered by the smoke is added:

    image = surface * T + in-scattered light

All colours are linear RGB. This is a model of appearance, not a validated radiative-transfer simulation.
"""

import math
from collections.abc import Callable

import numpy as np
import torch

from smokedrive.imaging import add_lamps, clean_distance, sky_mask, srgb_to_linear
from smokedrive.smoke.block_march import BlockMarch
from smokedrive.smoke.field import SmokeField

EXTINCTION_RGB = (0.80, 1.00, 1.25)  # blue is lost first; visibility is defined on green
AMBER_AIRLIGHT = (0.22, 0.15, 0.09)  # colour of thick wildfire smoke in daylight
RAYS_PER_CHUNK = 1 << 17  # keeps the ray march at about 1 GB of GPU memory


class SmokeLook:
    """Composites one smoke field over camera images.

    airlight     colour of the light scattered by the smoke
    sky_share    function t -> 0..1, how much of the sky is hidden by smoke aloft
    lamp_mask    (brightness where a pixel starts to count as a lamp, width of the ramp); lamps shine further through
                 smoke than painted surfaces and get a glow
    use_blocks   march one ray per 2x2 pixels and refine at edges (about 3x faster, differences below 1/255 on average)
    """

    max_distance = 1500.0

    def __init__(
        self,
        field: SmokeField,
        airlight: tuple = AMBER_AIRLIGHT,
        sky_share: Callable = lambda t: 1.0,
        lamp_mask: tuple[float, float] = (0.55, 0.35),
        n_steps: int = 96,
        use_blocks: bool = False,
        device: str = "cuda",
    ):
        """Set up how the smoke is drawn."""
        self.field = field
        self.device = torch.device(device)
        self.airlight = airlight
        self.sky_share = sky_share
        self.lamp_mask = lamp_mask
        self.n_steps = n_steps
        self.use_blocks = use_blocks
        self.extinction = torch.tensor(EXTINCTION_RGB, device=self.device)

    # ---- ray march ----

    @torch.no_grad()
    def march(
        self, origin: np.ndarray, dirs: torch.Tensor, distance: torch.Tensor, t: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Follow rays through the smoke and get scattered light and transmission."""
        points, step = self.sample_positions(origin, dirs, distance)
        beta = self.field.sample(points, t)
        colour = self.scattered_colour(points, beta, t)
        optical_depth = beta[..., None] * step[..., None] * self.extinction
        before = torch.cumsum(optical_depth, 1) - optical_depth
        light = (torch.exp(-before) * (1 - torch.exp(-optical_depth)) * colour).sum(1)
        return light, torch.exp(-optical_depth.sum(1))

    def sample_positions(
        self, origin: np.ndarray, dirs: torch.Tensor, distance: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get sample points and step lengths along the rays, closer together near the camera."""
        n = self.n_steps
        origin = torch.as_tensor(np.asarray(origin, float), device=self.device, dtype=torch.float32)
        length = torch.clamp(distance, max=self.max_distance)[:, None]
        u = (torch.arange(n, device=self.device) + 0.5) / n
        step = length * (((u + 0.5 / n) ** 2) - ((u - 0.5 / n) ** 2))[None]
        return origin + dirs[:, None, :] * (length * u[None] ** 2)[..., None], step

    def scattered_colour(self, points: torch.Tensor, beta: torch.Tensor, t: float) -> torch.Tensor:
        """Get the colour of the scattered light at each sample."""
        return torch.tensor(self.airlight, device=self.device).expand(*beta.shape, 3)

    def march_image(
        self, origin: np.ndarray, dirs: torch.Tensor, distance: torch.Tensor, t: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Follow the rays of all pixels."""
        height, width = dirs.shape[:2]
        if self.use_blocks:
            return BlockMarch(self, origin, dirs, height, width, t).full(distance)
        return self.march_in_chunks(origin, dirs.reshape(-1, 3), distance, t)

    def march_in_chunks(
        self, origin: np.ndarray, dirs: torch.Tensor, distance: torch.Tensor, t: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Do the same as march in parts, to save GPU memory."""
        parts = [
            self.march(origin, dirs[a : a + RAYS_PER_CHUNK], distance[a : a + RAYS_PER_CHUNK], t)
            for a in range(0, dirs.shape[0], RAYS_PER_CHUNK)
        ]
        return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])

    # ---- sky ----

    def smoke_sky(self, dirs: torch.Tensor, sun_dir: np.ndarray | None) -> torch.Tensor:
        """Draw the sky as seen through thick smoke: amber at the horizon, darker overhead, with a dim red sun."""
        elevation = (dirs[:, 2].clamp(min=0) / 0.6).clamp(0, 1)
        airlight = torch.tensor(self.airlight, device=self.device)
        sky = airlight * (1.0 - 0.6 * elevation * elevation * (3 - 2 * elevation))[:, None]
        if sun_dir is None:
            return sky
        sun = torch.as_tensor(np.asarray(sun_dir, float), device=self.device, dtype=torch.float32)
        angle = torch.acos((dirs @ sun).clamp(-1, 1))
        disc = torch.clamp((math.radians(1.6) - angle) / math.radians(0.8), 0, 1)
        halo = torch.exp(-angle / math.radians(6.0)) * 0.25
        return sky + (disc * 1.2 + halo)[:, None] * torch.tensor((1.0, 0.30, 0.08), device=self.device)

    # ---- whole image ----

    @torch.no_grad()
    def compose(
        self,
        rgb: np.ndarray,
        distance: np.ndarray,
        dirs: torch.Tensor,
        origin: np.ndarray,
        t: float,
        sun_dir: np.ndarray | None = None,
    ) -> torch.Tensor:
        """Add the smoke to a clean image and return it in linear colours (3, H, W)."""
        height, width = distance.shape
        distance = clean_distance(distance, self.device)
        # Pixels next to the sky are treated as sky: antialiased foliage edges carry sky colour at the tree's distance
        # and would show as bright halos.
        is_sky = sky_mask(distance)
        distance = torch.where(is_sky, torch.full_like(distance, 1e6), distance).reshape(-1)
        is_sky = is_sky.reshape(-1)
        surface = srgb_to_linear(rgb, self.device)

        light, transmission = self.march_image(origin, dirs, distance, t)
        share = float(self.sky_share(t))
        sky = surface * (1 - share) + self.smoke_sky(dirs.reshape(-1, 3), sun_dir) * share
        out = light + transmission * torch.where(is_sky[:, None], sky, surface)

        start, width_of_ramp = self.lamp_mask
        lamp = ((surface.max(1).values - start) / width_of_ramp).clamp(0, 1) * (~is_sky)
        green = transmission[:, 1:2]
        return add_lamps(out, surface * lamp[:, None], green, 1 - green, height, width)
