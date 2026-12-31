"""The smoke on the highways: a bank with ragged edges and a billowing top, thin haze around it, and burning land.

Clear air is drawn here too, because it has a little haze, a brighter sky and the smoke columns of a fire if there is
one near the road.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

from smokedrive.config import MAX_DIMMING
from smokedrive.imaging import KOSCHMIEDER, LUMA, SKY_DISTANCE, add_lamps, clean_distance, srgb_to_linear
from smokedrive.scenes.highway import HighwayScene
from smokedrive.scenes.light import LIGHTS
from smokedrive.smoke.base import Smoke
from smokedrive.smoke.block_march import BlockMarch
from smokedrive.smoke.field import NOISE_SPREAD, SmokeField, grid_points, interpolate
from smokedrive.smoke.levels import HighwayLevel, highway_level, wide_sun
from smokedrive.smoke.look import SmokeLook
from smokedrive.smoke.noise import fbm, smoothstep

DARK_SMOKE = (0.095, 0.080, 0.065)  # colour of dark smoke, whatever the light
FIRE_LIGHT = (1.0, 0.42, 0.10)
HEADLIGHT_COLOUR = (1.0, 0.95, 0.86)
COLUMN_VISIBILITY = 40.0  # metres, in the core of a smoke column just above the fire


class HighwaySmoke(Smoke):
    """The air of one run on a highway."""

    def __init__(self, scene: HighwayScene, condition: str, seed: int = 0, device: str = "cuda"):
        """Set up the smoke for one condition."""
        script = scene.script
        self.level = highway_level(condition, script.visibility, haze_when_clear=not (script.fire or scene.night))
        self.field = HighwayField(scene, self.level, seed, device)
        self.look = HighwayLook(self.field, scene, self.level, device)

    def update(self, t: float, car: dict) -> float:
        """Move the smoke to a new moment and get the share of sunlight that reaches the car."""
        place = car["x"], car["y"]
        self.field.build(t, place, car["z"])
        self.look.point_headlights(car)
        return self.field.vertical_transmission(place, car["z"], t) * (1.0 - MAX_DIMMING * self.level.smoke_aloft)

    def sun_spread(self, t: float, car: dict) -> float:
        """Get how much the smoke widens the sun, which may only show while the smoke hides the sky."""
        return 1.0 if wide_sun(self.level.sky_share) else 0.0


# ---- density ----


class HighwayField(SmokeField):
    """The density of the smoke. A second, coarser grid holds the smoke that is further away."""

    FAR_CELL, FAR_HALF_WIDTH = 9.0, 900.0

    def __init__(self, scene: HighwayScene, level: HighwayLevel, seed: int = 0, device: str = "cuda"):
        """Describe the smoke, which is computed later by build."""
        ramp = scene.script.bank[2] * level.front_scale
        super().__init__(
            lambda t: level.haze,
            coarse_noise=0.8,
            fine_noise=0.6,
            bank=scene.smoke_bank(level.visibility, ramp),
            layer_height=160.0,
            seed=seed,
            device=device,
        )
        self.level = level
        self.flames = scene.flames()
        self.shade_variation = LIGHTS[scene.script.light].airlight_variation
        s = np.minimum(scene.bank_start - 100.0 + 5.0 * np.arange(220), scene.road.s[-1] - 1.0)
        self.road_z = torch.tensor(scene.road.centre_line(s)[2], device=self.device, dtype=torch.float32)

    def build(self, t: float, center: tuple[float, float], z_road: float):
        """Fill both grids around the car for this moment."""
        self.now = float(t)
        super().build(t, center, z_road)
        cell, half = self.FAR_CELL, self.FAR_HALF_WIDTH
        n, n_vertical = int(2 * half / cell), 72 if self.flames else 40
        corner = center[0] - half, center[1] - half, z_road - 100.0
        points = grid_points(*corner, n, n_vertical, cell, self.device)
        shade = torch.ones(points.shape[:-1], device=self.device)
        if self.shade_variation > 0:
            drift = torch.tensor([2.5 * t, 0.9 * t, 0.3 * t], device=self.device)
            shade = (1.0 + self.shade_variation * _noise((points - drift) / 38.0, 41)).clamp(0.6, 1.45)
        self.far_grid = torch.stack([self.density(points, t), shade], 0)[None]
        self.far_corner = torch.tensor(corner, device=self.device, dtype=torch.float32)
        self.far_size = torch.tensor([n * cell, n * cell, n_vertical * cell], device=self.device)

    def sample(self, points: torch.Tensor, t: float) -> torch.Tensor:
        """Read the extinction from the grids, and compute it directly where they end."""
        g = self.grid_coordinates(points)
        beta = interpolate(self.grid, g)
        outside = ~(g.abs() <= 1).all(-1)
        if outside.any():
            g = self._far_coordinates(points)
            beta = torch.where(outside, interpolate(self.far_grid, g)[0], beta)
            outside &= ~(g.abs() <= 1).all(-1)
        if outside.any():
            height = points[..., 2] - self.z_road
            high = outside & (height > (550.0 if self.flames else 250.0))  # above everything but the haze
            low = outside & ~high
            beta[high] = self.even_extinction(t) * torch.exp(-(height[high] - 10.0) / self.layer_height)
            if low.any():
                beta[low] = self.density(points[low], t)
        if math.isfinite(self.level.visibility):
            limit = self.level.thickest * KOSCHMIEDER / self.level.visibility
            if self.flames:  # thin smoke on the road should not make the columns of the fire thinner
                limit = max(limit, 1.3 * KOSCHMIEDER / COLUMN_VISIBILITY)
            beta = beta.clamp(max=limit)
        return beta

    def shade(self, points: torch.Tensor) -> torch.Tensor:
        """Get how light or dark the smoke is at each point, around 1."""
        g = self._far_coordinates(points)
        return torch.where((g.abs() <= 1).all(-1), interpolate(self.far_grid, g)[1], 1.0)

    def _far_coordinates(self, points: torch.Tensor) -> torch.Tensor:
        """Convert world points to coordinates in the coarse grid, which go from -1 to 1."""
        return (points - self.far_corner) / self.far_size * 2 - 1

    def bank_density(self, points: torch.Tensor) -> torch.Tensor:
        """Compute the smoke bank and the columns of the fire, without fine texture."""
        x, y, z = points.unbind(-1)
        bank, now = self.bank, self.now
        large = _noise(torch.stack([x, y, torch.zeros_like(x)], -1) / 95.0, self.seed + 5)
        small = _noise(points / 28.0, self.seed + 9)
        # Both edges are pushed to and fro by the same noise, so the bank keeps its length.
        ragged = 22.0 * large + 6.0 * small
        past_front = (x - bank["p0"][0]) * bank["u0"][0] + (y - bank["p0"][1]) * bank["u0"][1]
        past_end = (x - bank["p1"][0]) * bank["u1"][0] + (y - bank["p1"][1]) * bank["u1"][1]
        inside = smoothstep((past_front + ragged) / bank["edge"])
        inside = inside * (1 - smoothstep((past_end + ragged) / bank["edge"]))
        if self.level.layer_top is None:
            road_z = bank["z0"] + bank["slope"] * (past_front + ragged).clamp(0.0, 500.0)
            top, softness = 22.0 + 9.0 * large + 4.0 * small, 14.0
        else:
            road_z = self._road_height(past_front)
            top, softness = self.level.layer_top + 0.9 * large + 0.5 * small, 2.5
        height = torch.exp(-(z - road_z - top).clamp(min=0) / softness)

        strength, size, lowest, highest = self.level.pockets
        drifting = torch.stack([x - 2.0 * now, y - 0.7 * now, 0.35 * z], -1)
        pockets = (1.0 + strength * _noise(drifting / size, self.seed + 31)).clamp(lowest, highest)
        density = KOSCHMIEDER / self.level.visibility * inside * height * pockets
        return density + self._fire_columns(points) if self.flames else density

    def _road_height(self, past_front: torch.Tensor) -> torch.Tensor:
        """Get the height of the road next to a point, from its distance past the start of the bank."""
        k = ((past_front + 100.0) / 5.0).clamp(0, len(self.road_z) - 1.001)
        i = k.long()
        return self.road_z[i] + (self.road_z[i + 1] - self.road_z[i]) * (k - i)

    def _fire_columns(self, points: torch.Tensor) -> torch.Tensor:
        """Compute the smoke that rises from the flames, leans with the wind and widens as it goes up."""
        now = self.now
        rising = points - torch.tensor([1.2 * now, 0.4 * now, 3.5 * now], device=self.device)
        sway_x, sway_y = _noise(rising / 34.0, self.seed + 51), _noise(rising / 34.0, self.seed + 57)
        texture = (1.0 + 0.55 * _noise(rising / 13.0, self.seed + 63)).clamp(0.15, 2.4)
        total = torch.zeros(points.shape[:-1], device=self.device)
        for x, y, z in self.flames:
            up = (points[..., 2] - z).clamp(min=0.0)
            width = 7.0 + 0.30 * up
            dx = points[..., 0] - (x + 0.45 * up + 0.45 * width * sway_x)
            dy = points[..., 1] - (y + 0.15 * up + 0.45 * width * sway_y)
            across = 1.0 / (1.0 + (dx**2 + dy**2) / (1.6 * width * width)) ** 3
            fade = torch.exp(-((up / 170.0) ** 2)) * torch.sigmoid((points[..., 2] - z + 0.5) / 0.6)
            total = total + across * (7.0 / width) ** 1.2 * fade
        return KOSCHMIEDER / COLUMN_VISIBILITY * total * texture


# ---- colours ----


class HighwayLook(SmokeLook):
    """Draws the smoke and the sky."""

    def __init__(self, field: HighwayField, scene: HighwayScene, level: HighwayLevel, device: str = "cuda"):
        """Set up how the smoke is drawn."""
        self.clear = not math.isfinite(level.visibility)
        self.night = scene.night
        self.light = LIGHTS[scene.script.light]
        super().__init__(
            field,
            airlight=smoke_colour(scene, self.clear),
            sky_share=lambda t: level.sky_share,
            n_steps=128 if field.flames else 96,
            device=device,
        )
        self.luma = torch.tensor(LUMA, device=self.device)
        self.flames = torch.tensor(field.flames, device=self.device, dtype=torch.float32)
        self.horizon = None  # colour of the sky just above the horizon, measured on the first image
        self.headlights = None

    def point_headlights(self, car: dict):
        """Remember where our headlights are and that they point along the car, 1 degree down."""
        ahead = torch.tensor([math.cos(car["yaw"]), math.sin(car["yaw"]), 0.0], device=self.device)
        down = torch.tensor([0.0, 0.0, 1.0], device=self.device)
        lamps = torch.tensor([car["x"], car["y"], car["z"] + 0.66], device=self.device) + 3.0 * ahead
        self.headlights = lamps, ahead * math.cos(math.radians(1.0)) - down * math.sin(math.radians(1.0))

    def sample_positions(
        self, origin: np.ndarray, dirs: torch.Tensor, distance: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get sample points along the rays, shifted a little for each ray so that no stripes appear."""
        n = self.n_steps
        origin = torch.as_tensor(np.asarray(origin, float), device=self.device, dtype=torch.float32)
        length = torch.clamp(distance, max=self.max_distance)[:, None]
        mixed = 12.9898 * dirs[:, 0] * 97.0 + 78.233 * dirs[:, 1] * 89.0 + 37.719 * dirs[:, 2] * 83.0
        shift = torch.frac(43758.5453 * torch.sin(mixed))  # in (-1, 1): below 0, a ray stops up to 3 % short of its end
        u = (torch.arange(n, device=self.device)[None] + shift[:, None]) / n
        step = length * ((u + 0.5 / n).clamp(max=1.0) ** 2 - (u - 0.5 / n).clamp(min=0.0) ** 2)
        return origin + dirs[:, None, :] * (length * u**2)[..., None], step

    def scattered_colour(self, points: torch.Tensor, beta: torch.Tensor, t: float) -> torch.Tensor:
        """Get the colour of the scattered light at each sample: daylight, our headlights and the fire."""
        colour = self._daylight_in_smoke(points)
        if self.night and not self.clear:
            colour = colour + self._headlights_in_smoke(points)
        if len(self.flames):
            near = sum(1.0 / (1.0 + ((points - flame) ** 2).sum(-1) / 400.0) for flame in self.flames)
            glow = 0.25 * (0.6 if self.night else 0.10) * near.clamp(max=1.5)
            colour = colour + glow[..., None] * torch.tensor(FIRE_LIGHT, device=self.device)
        return colour

    def _daylight_in_smoke(self, points: torch.Tensor) -> torch.Tensor:
        """Smoke is darker near the ground than higher up, and has lighter and darker parts."""
        airlight = torch.tensor(self.airlight, device=self.device)
        height = points[..., 2] - self.field.z_road
        if self.clear and self.horizon is not None:
            if not len(self.flames):
                return (0.95 * self.horizon).expand(*points.shape)
            # smoke columns are sooty at the bottom and spread into lighter smoke
            k = 0.30 + 0.50 * smoothstep((height - 5.0) / 250.0)
            tint = torch.tensor((1.0, 0.95, 0.87), device=self.device)
            return (self.horizon @ self.luma * k * self.field.shade(points))[..., None] * tint
        if self.light.airlight_variation == 0 or (self.clear and not len(self.flames)):
            return airlight.expand(*points.shape)
        k = 0.72 + 0.28 * smoothstep((height - 2.0) / 45.0)
        return airlight * (k * self.field.shade(points))[..., None]

    def _headlights_in_smoke(self, points: torch.Tensor) -> torch.Tensor:
        """Light of our low beams that the smoke in front of the car throws back."""
        lamps, axis = self.headlights
        offset = points - lamps
        ahead = offset @ axis
        sideways = offset @ torch.stack([-axis[1], axis[0], torch.zeros_like(axis[0])])
        across = torch.atan2(sideways, ahead.clamp(min=1e-3))
        upward = torch.atan2(offset[..., 2], ahead.clamp(min=1e-3))
        beam = torch.exp(-((across / 0.42) ** 2)) * torch.exp(-((upward / 0.20) ** 2)) * (ahead > 0)
        beam = beam * torch.sigmoid((0.012 - upward) / 0.006)  # sharp upper edge of a low beam
        distance = offset.norm(dim=-1).clamp(min=0.3)
        colour = torch.tensor(HEADLIGHT_COLOUR, device=self.device)
        return 0.5 * (beam / (1.0 + (distance / 9.0) ** 2))[..., None] * colour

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
        surface = srgb_to_linear(rgb, self.device)
        rays = dirs.reshape(-1, 3)
        is_sky = (distance >= SKY_DISTANCE).reshape(-1)
        if self.clear and not self.night and self.horizon is None:
            self._measure_horizon(surface, is_sky, rays)
        # Pixels where leaves and sky meet are a mixture of both.
        near_sky = F.avg_pool2d(is_sky.float().reshape(1, 1, height, width), 3, 1, 1, count_include_pad=False)
        sky_part = torch.where(is_sky, 1.0, (1.6 * near_sky.reshape(-1)).clamp(0, 1))

        march = BlockMarch(self, origin, dirs, height, width, t)
        light, trans = march.full(torch.where(is_sky, 1e6, distance.reshape(-1)))
        sky = self._sky(surface, rays, is_sky, sun_dir if self.light.sun_visible else None, float(self.sky_share(t)))
        out = light + trans * torch.where(is_sky[:, None], sky, surface)
        edge = (~is_sky & (sky_part > 0)).nonzero()[:, 0]
        if len(edge):
            sky_light, sky_trans = march.at(edge, 1e6)
            part = sky_part[edge][:, None]
            out[edge] = (1 - part) * out[edge] + part * (sky_light + sky_trans * sky[edge])
            trans[edge] = (1 - part) * trans[edge] + part * sky_trans
        lamp, green = surface * self._is_lamp(surface, is_sky)[:, None], trans[:, 1:2]
        return add_lamps(out, lamp, green, 1 - green, height, width)

    def _measure_horizon(self, surface: torch.Tensor, is_sky: torch.Tensor, rays: torch.Tensor):
        """Find the colour of the sky just above the horizon."""
        low = is_sky & (rays[:, 2] > 0.009) & (rays[:, 2] < 0.07)
        if int(low.sum()) > 400:
            self.horizon = surface[low].median(0).values

    def _is_lamp(self, surface: torch.Tensor, is_sky: torch.Tensor) -> torch.Tensor:
        """Tell lamps, which are bright and colourful or glaring, from white cars in the sun (0 to 1)."""
        highest, lowest = surface.max(1).values, surface.min(1).values
        colourful = ((highest - lowest) / highest.clamp(min=1e-4) - 0.30) / 0.30
        glaring = (highest - 0.96) / 0.04
        kind = torch.maximum(colourful.clamp(0, 1), glaring.clamp(0, 1))
        return ((highest - 0.70) / 0.25).clamp(0, 1) * kind * ~is_sky

    # ---- sky ----

    def _sky(
        self, image: torch.Tensor, rays: torch.Tensor, is_sky: torch.Tensor, sun_dir: np.ndarray | None, hidden: float
    ) -> torch.Tensor:
        """Get the sky behind the smoke, of which a share is hidden by smoke high above."""
        sky = image if self.night else self._graded(image)
        if hidden > 0:
            return sky * (1 - hidden) + self.smoke_sky(rays, sun_dir) * hidden
        if self.night:
            return sky
        if self.light.sky_warmth > 0:
            low = (1.0 - rays[:, 2:3].clamp(min=0) / 0.30).clamp(0, 1) ** 2
            warm = torch.tensor([1.14, 1.0, 0.84], device=self.device)
            sky = sky * (1.0 + self.light.sky_warmth * low * (warm - 1.0))
        return sky if sun_dir is None else self._with_sun(sky, rays, is_sky, sun_dir)

    def _graded(self, image: torch.Tensor) -> torch.Tensor:
        """Brighten and mute the dark blue of the sky, but not the clouds."""
        luma = (image @ self.luma)[:, None]
        lift = 1.0 + (self.light.sky_lift - 1.0) * (1.0 - luma / 0.5).clamp(0, 1)
        return (luma + self.light.sky_saturation * (image - luma)) * lift

    def _with_sun(
        self, sky: torch.Tensor, rays: torch.Tensor, is_sky: torch.Tensor, sun_dir: np.ndarray
    ) -> torch.Tensor:
        """Draw the sun with its glare. The sky images have a flat patch where the sun was."""
        sun = torch.as_tensor(np.asarray(sun_dir, float), device=self.device, dtype=torch.float32)
        angle = torch.acos((rays @ sun).clamp(-1, 1))
        patch = (angle < math.radians(7.0)) & is_sky
        if not patch.any():
            return sky
        ring = is_sky & (angle >= math.radians(7.0)) & (angle < math.radians(9.5))
        around = sky[ring].median(0).values if int(ring.sum()) > 20 else sky[patch].min(0).values
        sky = torch.where(patch[:, None], around[None], sky)
        core = ((math.radians(0.9) - angle) / math.radians(0.4)).clamp(0, 1)
        halo = 0.35 * torch.exp(-angle / math.radians(3.5)) + 0.08 * torch.exp(-angle / math.radians(14.0))
        glare = halo[:, None] * torch.tensor((1.0, 0.97, 0.92), device=self.device)
        return torch.maximum(sky, core[:, None] * 4.0) + glare


def smoke_colour(scene: HighwayScene, clear: bool) -> tuple[float, float, float]:
    """Get the colour of the light that the smoke of a scene scatters."""
    kind = scene.script.smoke_colour
    colour = np.array(DARK_SMOKE if kind == "dark" else LIGHTS[scene.script.light].airlight)
    luma = float(colour @ np.array(LUMA))
    if clear and not scene.night:  # only haze or smoke columns in the sun: light, warm grey
        return tuple(1.25 * luma * np.array([1.0, 0.96, 0.90]))
    if kind == "grey":
        colour = 0.25 * colour + 0.75 * luma * np.array([1.04, 1.0, 0.94])
    elif kind in ("orange", "brown"):
        colour = colour * np.array({"orange": [1.12, 0.92, 0.62], "brown": [0.92, 0.86, 0.74]}[kind])
    if scene.night and scene.script.fire:
        colour = colour * np.array([1.5, 0.95, 0.55])
    return tuple(float(c) for c in colour)


def _noise(points: torch.Tensor, seed: int) -> torch.Tensor:
    """Get noise with mean 0 and standard deviation 1."""
    return (fbm(points, 2, seed) - 0.5) / NOISE_SPREAD
