"""The smoke on the country road: even smoke, which begins abruptly at the "50m_wall" level."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from smokedrive.config import MAX_DIMMING
from smokedrive.imaging import SKY_DISTANCE, clean_distance
from smokedrive.scenes.country import CountryScene
from smokedrive.scenes.timing import smoothstep
from smokedrive.smoke.field import LevelField, billow_shift
from smokedrive.smoke.highway_smoke import HighwayLook, HighwaySmoke
from smokedrive.smoke.levels import LEVELS, HighwayLevel, SmokeLevel
from smokedrive.smoke.noise import smoothstep as smooth_ramp

HAZE = 7000.0  # visibility in clear air
DIMMING, SUN_DIMMING = 0.75, 0.70  # of the daylight in thick smoke, and how much of that is the sun
SHARE_OUTSIDE = 0.25  # of the dimming and of the covered sky that is already there before the smoke begins
HAZE_BEFORE_FRONT = 0.055  # density before the smoke begins, compared with inside


class CountrySmoke(HighwaySmoke):
    """The air of one run on the country road."""

    def __init__(self, scene: CountryScene, condition: str, seed: int = 0, device: str = "cuda"):
        """Set up the smoke for one condition."""
        self.scene = scene
        fixed = condition in LEVELS
        self.level = LEVELS[condition] if fixed else SmokeLevel(scene.script.visibility, smoke_aloft=1.0, sky_share=1.0)
        if condition == "clear":
            self.level = SmokeLevel(HAZE, smoke_aloft=0.0, sky_share=0.0)
        self.field = CountryField(scene, self.level, scene.smoke_visibility(self.level.visibility, fixed), seed, device)
        in_smoke = math.inf if condition == "clear" else self.level.visibility
        self.look_level = HighwayLevel(in_smoke, HAZE, self.level.smoke_aloft, self.level.sky_share)
        self.look = HighwayLook(self.field, scene, self.look_level, device)
        self.airlight = self.look.airlight
        self.share_reached = 1.0

    def update(self, t: float, car: dict) -> float:
        """Move the smoke to a new moment and get the share of sunlight that reaches the car."""
        self.field.build(t, (car["x"], car["y"]), car["z"])
        if self.level.front:
            behind = self.scene.road.project(car["x"], car["y"])[0] - self.scene.script.front
            self.share_reached = SHARE_OUTSIDE + (1.0 - SHARE_OUTSIDE) * smoothstep(behind / 30.0)
        dimmed = DIMMING * self.level.smoke_aloft * self.share_reached
        brightness = (1.0 - SUN_DIMMING * dimmed) / (1.0 - SUN_DIMMING * DIMMING)
        self.look.airlight = tuple(brightness * colour for colour in self.airlight)
        self.look.sky_share = lambda t: self.level.sky_share * self.share_reached
        return 1.0 - MAX_DIMMING * dimmed

    def compose(self, rgb: np.ndarray, distance: np.ndarray, *args, **kwargs) -> torch.Tensor:
        """Add the smoke to an image, see HighwayLook.compose."""
        if math.isfinite(self.look_level.visibility):
            rgb = without_sparkles(rgb, distance, self.look.device)
        return super().compose(rgb, distance, *args, **kwargs)

    def sun_spread(self, t: float, car: dict) -> float:
        """Get how much the smoke widens the sun, fully once it hides the whole sky."""
        return min(1.0, max(0.0, (self.level.sky_share * self.share_reached - 0.7) / 0.3))


class CountryField(LevelField):
    """Even smoke, or an abrupt front across the road with thin haze before it."""

    # HighwayLook draws this field. It has no shade(), which works only while the country lights have no
    # airlight_variation.
    flames = ()

    def __init__(self, scene: CountryScene, level: SmokeLevel, visibility: float, seed: int = 0, device: str = "cuda"):
        """Describe the smoke, which is computed later by build."""
        super().__init__(
            lambda t: visibility,
            pockets=level.pockets and (*level.pockets, 0),
            layer_top=level.layer_top,
            terrain=scene.road,
            seed=seed,
            device=device,
        )
        self.front_edge = level.front
        self.front = [float(v) for v in scene.road.centre_line(scene.script.front)]

    def density(self, points: torch.Tensor, t: float) -> torch.Tensor:
        """Compute the extinction at world points."""
        out = super().density(points, t)
        if not self.front_edge:
            return out
        above = torch.clamp(points[..., 2] - self.z_road - 10.0, min=0)
        even = self.even_extinction(t) * torch.exp(-above / self.layer_height)
        return (0.35 * out + 0.65 * even) * self._behind_front(points)  # less texture, so that no gap hides the front

    def sample(self, points: torch.Tensor, t: float) -> torch.Tensor:
        """Read the extinction from the grid, or use the even smoke outside of it."""
        beta = super().sample(points, t)
        if not self.front_edge:
            return beta
        outside = ~(self.grid_coordinates(points).abs() <= 1).all(-1)
        return torch.where(outside, beta * self._behind_front(points), beta)

    def _behind_front(self, points: torch.Tensor) -> torch.Tensor:
        """Get a factor that rises to 1 at a billowing front."""
        x, y, _, heading = self.front
        shift = billow_shift(points, self.seed + 57)
        past = (points[..., 0] - x) * math.cos(heading) + (points[..., 1] - y) * math.sin(heading)
        return HAZE_BEFORE_FRONT + (1.0 - HAZE_BEFORE_FRONT) * smooth_ramp((past + shift) / self.front_edge)


def without_sparkles(rgb: np.ndarray, distance: np.ndarray, device: torch.device) -> np.ndarray:
    """Darken the bright sky between leaves, which has the distance of the leaves and would shine through the smoke."""
    image = torch.as_tensor(np.array(rgb), device=device).float()
    is_sky = (clean_distance(distance, device) >= SKY_DISTANCE).float()[None, None]
    is_solid = is_sky[0, 0] == 0

    beside_sky = (F.max_pool2d(is_sky, 9, 1, 4)[0, 0] > 0) & is_solid
    highest = image.max(-1).values
    too_bright = beside_sky & (highest > 222.0)  # would count as a lamp
    image = torch.where(too_bright[..., None], image * (222.0 / highest.clamp(min=1.0))[..., None], image)

    brightness = image.mean(-1)
    share_solid = F.avg_pool2d(1.0 - is_sky, 11, 1, 5)
    around = (F.avg_pool2d(brightness * (1.0 - is_sky), 11, 1, 5) / share_solid.clamp(min=1e-3))[0, 0]
    near_sky = (F.max_pool2d(is_sky, 13, 1, 6)[0, 0] > 0) & is_solid
    sparkles = near_sky & (brightness > 1.45 * around) & (brightness > 70.0)
    image = torch.where(sparkles[..., None], image * (1.1 * around / brightness.clamp(min=1.0))[..., None], image)
    return image.round().clamp(0, 255).byte().cpu().numpy()
