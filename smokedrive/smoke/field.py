"""The smoke itself: a 3-D extinction field beta(x, y, z, t) in 1/m.

Because the field is known exactly, so is the transmission from the camera to every pixel and every road user; no
depth or visibility has to be estimated afterwards.

Visibility V and extinction are linked by Koschmieder's law, beta = 3.912 / V: at distance V the contrast of a dark
object has dropped to 2 %.
"""

from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F

from smokedrive.imaging import KOSCHMIEDER, transmission_along
from smokedrive.scenes.city_streets import CityRoad
from smokedrive.scenes.mountain_road import MountainRoad
from smokedrive.smoke.noise import fbm, smoothstep

NOISE_SPREAD = 0.12  # standard deviation of fbm() around 0.5


class SmokeField:
    """Even smoke that fills the valley, optionally with a smoke bank across the road.

    visibility   function t -> visibility in metres of the even smoke at road level (math.inf = clear air)
    bank         None, or the dictionary returned by the scene's smoke_bank(): two planes across the road, `p0` and
                 `p1`, with road directions `u0` and `u1`; between them the visibility is `V`, reached over `edge`
                 metres; `z0` and `slope` give the height of the road along the bank

    Every step the field is sampled onto a grid around the car (build), which the ray march then reads (sample).
    """

    # The grid around the car: how far it reaches to each side, the size of its cells and the number of cells up.
    HALF_WIDTH, CELL, N_VERTICAL = 300.0, 3.125, 56
    # The grid reaches this far below the road, for roads that run along a slope.
    GRID_BELOW_ROAD = 100.0

    def __init__(
        self,
        visibility: Callable,
        wind: tuple[float, float] = (3.0, 1.0),
        coarse_noise: float = 0.6,
        fine_noise: float = 0.45,
        bank: dict | None = None,
        layer_height: float = 120.0,
        seed: int = 0,
        device: str = "cuda",
    ):
        """Describe the smoke, which is computed later by build."""
        self.visibility = visibility
        self.wind = np.asarray(wind, float)
        self.coarse_noise, self.fine_noise = coarse_noise, fine_noise
        self.bank = bank
        self.layer_height = layer_height
        self.n = int(2 * self.HALF_WIDTH / self.CELL)
        self.seed = seed
        self.device = torch.device(device)
        self.grid = None

    # ---- density ----

    def even_extinction(self, t: float) -> float:
        """Get the extinction of the even smoke in 1/m."""
        visibility = self.visibility(t)
        return 0.0 if not np.isfinite(visibility) else KOSCHMIEDER / visibility

    def density(self, points: torch.Tensor, t: float) -> torch.Tensor:
        """Compute the extinction at world points in 1/m, with its drifting texture."""
        even = self.even_extinction(t)
        if even == 0.0 and self.bank is None:
            base = torch.zeros(points.shape[:-1], device=self.device)
        else:
            drift = torch.tensor([self.wind[0] * t, self.wind[1] * t, 0.0], device=self.device, dtype=points.dtype)
            noise = fbm((points - drift) / 60.0, 3, self.seed)
            noise = torch.clamp(1.0 + self.coarse_noise * (noise - 0.5) / NOISE_SPREAD * 0.5, min=0.15)
            above = torch.clamp(points[..., 2] - self.z_road - 10.0, min=0)
            base = even * noise * torch.exp(-above / self.layer_height)
            if self.bank is not None:
                # The bank gets a third of the noise. With all of it, 40 m of road can lie in one thin patch and the
                # visibility in the bank ends up about 1.5 times its nominal value.
                base = base + self.bank_density(points) * (1.0 + 0.33 * (noise - 1.0))
        drift = torch.tensor([3.5 * t, 1.5 * t, 0.4 * t], device=self.device, dtype=points.dtype)
        noise = fbm((points - drift) / 12.0, 2, self.seed + 17)
        return base * torch.clamp(1.0 + self.fine_noise * (noise - 0.5) / NOISE_SPREAD, 0.2, 2.5)

    def bank_density(self, points: torch.Tensor) -> torch.Tensor:
        """Compute the extinction of the smoke bank alone, without texture."""
        bank = self.bank
        past_front = _distance_past(points, bank["p0"], bank["u0"])
        past_end = _distance_past(points, bank["p1"], bank["u1"])
        inside = smoothstep(past_front / bank["edge"]) * (1 - smoothstep(past_end / bank["edge"]))
        road_z = bank["z0"] + bank["slope"] * past_front
        height = torch.exp(-torch.clamp(points[..., 2] - road_z - 15.0, min=0) / 40.0)
        return (KOSCHMIEDER / bank["V"]) * inside * height

    # ---- grid ----

    def build(self, t: float, center: tuple[float, float], z_road: float):
        """Fill the grid around the car for this moment."""
        self.x0, self.y0 = center[0] - self.HALF_WIDTH, center[1] - self.HALF_WIDTH
        self.z0, self.z_road = z_road - self.GRID_BELOW_ROAD, z_road
        points = grid_points(self.x0, self.y0, self.z0, self.n, self.N_VERTICAL, self.CELL, self.device)
        self.grid = self.density(points, t)[None, None]

    def grid_coordinates(self, points: torch.Tensor) -> torch.Tensor:
        """Convert world points to grid coordinates, which go from -1 to 1."""
        return torch.stack(
            [
                (points[..., 0] - self.x0) / (self.n * self.CELL) * 2 - 1,
                (points[..., 1] - self.y0) / (self.n * self.CELL) * 2 - 1,
                (points[..., 2] - self.z0) / (self.N_VERTICAL * self.CELL) * 2 - 1,
            ],
            -1,
        )

    def sample(self, points: torch.Tensor, t: float) -> torch.Tensor:
        """Read the extinction from the grid, or use the even smoke outside of it."""
        g = self.grid_coordinates(points)
        beta = interpolate(self.grid, g)
        inside = (g.abs() <= 1).all(-1)
        if (~inside).any():
            above = torch.clamp(points[..., 2] - self.z_road - 10.0, min=0)
            even = self.even_extinction(t) * torch.exp(-above / self.layer_height)
            beta = torch.where(inside, beta, even)
        return beta

    # ---- transmission ----

    @torch.no_grad()
    def transmission_to(
        self, origin: np.ndarray, targets: np.ndarray, t: float, n_steps: int = 96
    ) -> tuple[np.ndarray, np.ndarray]:
        """Get the share of light that reaches the camera from each target, and how far away the target is."""
        o = torch.as_tensor(origin, device=self.device, dtype=torch.float32)
        targets = torch.as_tensor(np.asarray(targets, float), device=self.device, dtype=torch.float32).reshape(-1, 3)
        share, distance = transmission_along(lambda points: self.sample(points, t), o, targets, n_steps)
        return share.cpu().numpy(), distance.cpu().numpy()

    @torch.no_grad()
    def vertical_transmission(
        self, xy: tuple[float, float], z: float, t: float, top: float = 600.0, n_steps: int = 48
    ) -> float:
        """Get the share of sunlight that reaches the car from straight above."""
        heights = z + (torch.arange(n_steps, device=self.device) + 0.5) / n_steps * top
        points = torch.stack([torch.full_like(heights, xy[0]), torch.full_like(heights, xy[1]), heights], -1)
        return float(torch.exp(-(self.sample(points, t) * (top / n_steps)).sum()))


class LevelField(SmokeField):
    """The smoke of the dataset look: SmokeField plus the shapes that the smoke levels need. The front of a smoke bank
    billows instead of being a flat curtain.

    pockets      None, or (strength, size in m, pattern): thicker and thinner pockets that drift with the wind; every
                 number `pattern` gives other random places
    layer_top    None, or the height in metres of a low-lying layer that follows the terrain
    terrain      the road with the height map, only needed with layer_top
    """

    def __init__(
        self,
        *args,
        pockets: tuple | None = None,
        layer_top: float | None = None,
        terrain: MountainRoad | CityRoad | None = None,
        **kwargs,
    ):
        """Describe the smoke, with the extra shapes explained above."""
        super().__init__(*args, **kwargs)
        self.pockets, self.layer_top = pockets, layer_top
        if layer_top is not None:
            self._terrain_z = torch.tensor(np.asarray(terrain.terrain, np.float32), device=self.device)[None, None]
            self._terrain_x = float(terrain.grid_x[0]), float(terrain.grid_x[-1])
            self._terrain_y = float(terrain.grid_y[0]), float(terrain.grid_y[-1])

    def density(self, points: torch.Tensor, t: float) -> torch.Tensor:
        """Compute the extinction at world points, with pockets and ground layer."""
        out = super().density(points, t)
        if self.pockets:
            strength, size, pattern = self.pockets
            q = torch.stack([points[..., 0] - 2.0 * t, points[..., 1] - 0.7 * t, 0.35 * points[..., 2]], -1)
            noise = fbm(q / size, 2, self.seed + 31 + pattern)
            out = out * torch.clamp(1.0 + strength * (noise - 0.5) / NOISE_SPREAD, 0.15, 2.2)
        if self.layer_top is not None:
            out = out * self._ground_layer(points)
        return out

    def _ground_layer(self, points: torch.Tensor) -> torch.Tensor:
        """Get a factor that is 1 close to the ground and drops quickly above layer_top."""
        (x0, x1), (y0, y1) = self._terrain_x, self._terrain_y
        g = torch.stack([(points[..., 0] - x0) / (x1 - x0) * 2 - 1, (points[..., 1] - y0) / (y1 - y0) * 2 - 1], -1)
        z = F.grid_sample(
            self._terrain_z, g.reshape(1, -1, 1, 2).float(), mode="bilinear", padding_mode="border", align_corners=True
        ).reshape(points.shape[:-1])
        return torch.exp(-torch.clamp(points[..., 2] - z - self.layer_top, min=0) / 2.5)

    def bank_density(self, points: torch.Tensor) -> torch.Tensor:
        """Compute the smoke bank with a front that billows."""
        shift = billow_shift(points, self.seed + 57)
        ux, uy = self.bank["u0"]
        moved = torch.stack([points[..., 0] + shift * ux, points[..., 1] + shift * uy, points[..., 2]], -1)
        return super().bank_density(moved)

    def sample(self, points: torch.Tensor, t: float) -> torch.Tensor:
        """Read the extinction from the grid, and compute it directly outside where that is needed."""
        beta = super().sample(points, t)
        if self.bank is None and self.layer_top is None:
            return beta
        # The base class only knows the even smoke outside its grid. A bank or a layer that ends at the grid would show
        # as a straight edge in the sky, so evaluate it there.
        outside = ~(self.grid_coordinates(points).abs() <= 1).all(-1)
        if not outside.any():
            return beta
        if self.bank is not None:
            beta = beta.clone()
            chunks = points[outside].split(1 << 21)
            beta[outside] = torch.cat([self.density(chunk, t) for chunk in chunks])
            return beta
        return torch.where(outside, beta * self._ground_layer(points), beta)


def billow_shift(points: torch.Tensor, seed: int) -> torch.Tensor:
    """Get how far along the road a billowing front is pushed at each point: noise of spread 9 m, at most 20 m."""
    size = torch.tensor([24.0, 24.0, 15.0], device=points.device, dtype=points.dtype)
    return torch.clamp(9.0 * (fbm(points / size, 3, seed) - 0.5) / NOISE_SPREAD, -20, 20)


def grid_points(
    x0: float, y0: float, z0: float, n: int, n_vertical: int, cell: float, device: torch.device
) -> torch.Tensor:
    """Get the centres of all grid cells."""
    xs = x0 + (torch.arange(n, device=device) + 0.5) * cell
    ys = y0 + (torch.arange(n, device=device) + 0.5) * cell
    zs = z0 + (torch.arange(n_vertical, device=device) + 0.5) * cell
    z, y, x = torch.meshgrid(zs, ys, xs, indexing="ij")
    return torch.stack([x, y, z], -1)


def interpolate(grid: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Read values between the points of a grid."""
    values = F.grid_sample(
        grid, g.reshape(1, -1, 1, 1, 3).float(), mode="bilinear", padding_mode="border", align_corners=False
    )
    shape = g.shape[:-1]
    return values.reshape(shape) if grid.shape[1] == 1 else values.reshape(grid.shape[1], *shape)


def _distance_past(
    points: torch.Tensor, plane_point: tuple[float, float], road_direction: tuple[float, float]
) -> torch.Tensor:
    """Measure how far points are past a plane across the road."""
    return (points[..., 0] - plane_point[0]) * road_direction[0] + (points[..., 1] - plane_point[1]) * road_direction[1]
