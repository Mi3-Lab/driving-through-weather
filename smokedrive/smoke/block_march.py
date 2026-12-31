"""Faster ray march for full-HD images.

The rays of a 2x2 pixel block are almost parallel. The smoke is marched once per block to the nearest surface and,
where the block spans more than 1 % in distance, also to the farthest one. Every pixel then gets the value for its own
exact distance: optical depth is interpolated linearly in distance, scattered light linearly in transmission. Object
edges therefore stay sharp.
"""

from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from smokedrive.smoke.look import SmokeLook


class BlockMarch:
    """Marches the smoke once per 2x2 pixels for one image."""

    def __init__(self, look: "SmokeLook", origin: np.ndarray, dirs: torch.Tensor, height: int, width: int, t: float):
        """Average the rays of each block."""
        self.look, self.origin, self.t = look, origin, t
        self.height, self.width = height, width
        self.rows, self.columns = height // 2, width // 2  # height and width must be even
        mean = F.avg_pool2d(dirs.reshape(height, width, 3).permute(2, 0, 1)[None], 2)[0]
        mean = mean.permute(1, 2, 0).reshape(-1, 3)
        self.dirs = mean / mean.norm(dim=-1, keepdim=True)

    def full(self, distance: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """March the smoke and get scattered light and transmission for every pixel."""
        distance = distance.clamp(max=self.look.max_distance)
        image = distance.reshape(1, 1, self.height, self.width)
        far = F.max_pool2d(image, 2).reshape(-1)
        near = -F.max_pool2d(-image, 2).reshape(-1)

        light_near, trans_near = self._march(self.dirs, near)
        light_far, trans_far = light_near.clone(), trans_near.clone()
        spread = (far > near * 1.01).nonzero()[:, 0]
        if spread.numel():
            light_far[spread], trans_far[spread] = self._march(self.dirs[spread], far[spread])

        near, far = self._to_pixels(near[:, None])[:, 0], self._to_pixels(far[:, None])[:, 0]
        light_near, light_far = self._to_pixels(light_near), self._to_pixels(light_far)
        trans_near, trans_far = self._to_pixels(trans_near), self._to_pixels(trans_far)

        weight = ((distance - near) / (far - near).clamp(min=1e-6)).clamp(0, 1)[:, None]
        weight = torch.where((far > near * 1.01)[:, None], weight, torch.zeros_like(weight))
        tau_near, tau_far = -torch.log(trans_near.clamp(min=1e-12)), -torch.log(trans_far.clamp(min=1e-12))
        trans = torch.exp(-(tau_near + (tau_far - tau_near) * weight))
        share = ((trans_near - trans) / (trans_near - trans_far).clamp(min=1e-9)).clamp(0, 1)
        share = torch.where(trans_near - trans_far > 1e-7, share, weight)
        return light_near + (light_far - light_near) * share, trans

    def at(self, pixels: torch.Tensor, distance: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Get light and transmission for some pixels only, all at the same distance."""
        blocks = (pixels // self.width // 2) * self.columns + (pixels % self.width) // 2
        needed, which = torch.unique(blocks, return_inverse=True)
        far = torch.full((needed.numel(),), float(distance), device=pixels.device)
        light, trans = self._march(self.dirs[needed], far)
        return light[which], trans[which]

    def _march(self, dirs: torch.Tensor, distance: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """March along some of the block rays."""
        return self.look.march_in_chunks(self.origin, dirs, distance, self.t)

    def _to_pixels(self, blocks: torch.Tensor) -> torch.Tensor:
        """Repeat the values of each block for its four pixels."""
        image = blocks.reshape(self.rows, self.columns, -1)
        return image.repeat_interleave(2, 0).repeat_interleave(2, 1).reshape(self.height * self.width, -1)
