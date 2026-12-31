"""Camera model applied to every image, in clear air and in smoke, so both differ only by the smoke."""

import math
from collections.abc import Callable

import numpy as np
import torch

from smokedrive.imaging import gaussian_blur, luma_of
from smokedrive.scenes.light import Light


class Camera:
    """A dashcam: lagged auto exposure, sensor noise that grows with the gain, slight blur and vignetting.

    Deterministic for a given seed and frame number. One instance per camera stream.
    """

    LAG = 1.0 - math.exp(-1.0 / 5.0)  # share of the way the gain moves per image: 0.5 s lag at 10 images per second

    def __init__(
        self,
        shape: tuple[int, int],
        seed: int = 0,
        target: float = 0.13,
        gain_range: tuple[float, float] = (0.6, 2.5),
        device: str | torch.device = "cuda",
    ):
        """Set up one camera."""
        height, width = shape
        self.device = torch.device(device)
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, height, device=self.device),
            torch.linspace(-1, 1, width, device=self.device),
            indexing="ij",
        )
        self.vignette = (1.0 - 0.22 * (x * x * 0.8 + y * y * 0.6))[None]
        centre_weight = torch.exp(-(x * x + y * y) / 0.6)
        self.centre_weight = centre_weight / centre_weight.sum()
        self.target = target
        self.gain_range = gain_range
        self.gain = None
        self.seed = seed
        self.frame = 0

    @torch.no_grad()
    def __call__(self, linear: torch.Tensor) -> np.ndarray:
        """Turn an image in linear colours into the finished 8-bit picture."""
        self.update_gain(linear)
        x = self.add_noise(self.lens(linear) * self.gain * self.vignette)
        self.frame += 1
        x = self.tone(x.clamp(0, None))
        return (x.clamp(0, 1) ** (1 / 2.2) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()

    def lens(self, linear: torch.Tensor) -> torch.Tensor:
        """Blur the image slightly."""
        return gaussian_blur(linear, 0.6)

    def metered_gain(self, linear: torch.Tensor) -> float:
        """Find the gain that gives the middle of the image the right brightness."""
        luma = luma_of(linear[0], linear[1], linear[2])
        brightness = max(float((luma * self.centre_weight).sum()), 1e-4)
        return float(np.clip(self.target / brightness, *self.gain_range))

    def update_gain(self, linear: torch.Tensor):
        """Move the gain slowly towards the right value."""
        wanted = self.metered_gain(linear)
        self.gain = wanted if self.gain is None else self.gain + (wanted - self.gain) * self.LAG

    def add_noise(self, x: torch.Tensor) -> torch.Tensor:
        """Add sensor noise."""
        generator = torch.Generator(device=self.device).manual_seed(self.seed * 100003 + self.frame)
        sigma = torch.sqrt(0.0006 * self.gain * x.clamp(min=0) + (0.0015 * self.gain) ** 2)
        return x + sigma * torch.randn(x.shape, generator=generator, device=self.device)

    def tone(self, x: torch.Tensor) -> torch.Tensor:
        """Soften the highlights."""
        return x / (1 + 0.15 * x)


class CityCamera(Camera):
    """The camera of the city scenes. All cameras have the same exposure: `wanted_gain` returns the gain to use now."""

    def __init__(self, shape: tuple[int, int], wanted_gain: Callable[[], float], **kwargs):
        """Set up one camera."""
        super().__init__(shape, **kwargs)
        self.wanted_gain = wanted_gain

    def metered_gain(self, linear: torch.Tensor) -> float:
        """Get the given gain, whatever is in the image."""
        return self.wanted_gain()


class HighwayCamera(Camera):
    """The camera of the highway scenes. It keeps the exposure of its first images for the whole run.

    light                 the light of the scene, see scenes/light.py
    mute_strong_colours   for runs with smoke, in which very colourful cars would look as if they glow
    """

    HIGHLIGHTS = 0.62  # brighter than this, contrast is reduced
    STRONGEST_COLOUR = 1.3  # more colourful than this, colours are muted

    def __init__(self, shape: tuple[int, int], light: Light, mute_strong_colours: bool, **kwargs):
        """Set up one camera."""
        super().__init__(shape, target=light.exposure, gain_range=(0.2, 5.0), **kwargs)
        self.vignette = 1.0 - 0.25 * (1.0 - self.vignette)
        self.light, self.mute_strong_colours = light, mute_strong_colours
        self.white_balance = torch.tensor(light.white_balance, device=self.device).view(3, 1, 1)

    def update_gain(self, linear: torch.Tensor):
        """Set the gain on the first images only, once the light has settled."""
        if self.frame <= 2:
            self.gain = self.metered_gain(linear)

    def lens(self, linear: torch.Tensor) -> torch.Tensor:
        """Spread a little of all light over the whole image, then blur it slightly."""
        return super().lens(linear + self.light.glare * linear.mean(dim=(1, 2), keepdim=True))

    def tone(self, x: torch.Tensor) -> torch.Tensor:
        """Apply white balance, soften the highlights and adjust the colours."""
        x = super().tone(x) * self.white_balance
        above = (x - self.HIGHLIGHTS).clamp(min=0)
        x = torch.where(above > 0, self.HIGHLIGHTS + above / (1 + above / (1.04 - self.HIGHLIGHTS)), x)
        luma = luma_of(x[0:1], x[1:2], x[2:3])
        x = (luma + self.light.saturation * (x - luma)).clamp(min=0)
        if self.mute_strong_colours:
            luma, most = luma_of(x[0:1], x[1:2], x[2:3]), self.STRONGEST_COLOUR
            strength = (x - luma).abs().amax(0, keepdim=True) / (luma + 1e-3)
            above = (strength - most).clamp(min=0)
            muted = (most + above / (1 + above / most)) / strength.clamp(min=1e-6)
            x = torch.where(above > 0, luma + muted * (x - luma), x)
        return x
