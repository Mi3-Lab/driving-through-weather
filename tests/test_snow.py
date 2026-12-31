import math

import numpy as np
import pytest

from smokedrive.scenes.snow_road import AlpineRoad, resampled


def test_mountains_have_no_steps():
    """The nearest point of the road jumps between bends, which must not leave walls in the land."""
    terrain = AlpineRoad().terrain
    assert max(np.abs(np.diff(terrain, axis=axis)).max() for axis in (0, 1)) < 20.0  # metres between points 5 m apart


def test_far_land_meets_the_land_around_the_road():
    """The coarse land out to the horizon must not leave a step where the finer land around the road ends."""
    road = AlpineRoad()
    x, y = (np.arange(axis[0] - 1080.0, axis[-1] + 1080.0, 36.0) for axis in (road.grid_x, road.grid_y))
    far = resampled(x, y, road.land_to_horizon(x, y), road.grid_x, road.grid_y)
    border = np.ones(far.shape, dtype=bool)
    border[1:-1, 1:-1] = False
    assert np.abs(far - road.terrain)[border].max() < 10.0


def test_glare_fades_when_the_sun_leaves_the_image():
    """The glare of the sun must not switch off from one image to the next while our car turns."""
    torch = pytest.importorskip("torch")
    from smokedrive.weather.low_sun import add_sun

    height, width, half = 36, 64, math.radians(15.0)
    y, x = torch.meshgrid(torch.linspace(-half, half, height), torch.linspace(-half, half, width), indexing="ij")
    rays = torch.stack([torch.cos(y) * torch.cos(x), torch.cos(y) * torch.sin(x), -torch.sin(y)], -1).reshape(-1, 3)
    is_sky, black, white = (
        torch.ones(height * width, dtype=torch.bool),
        torch.zeros(3, height, width),
        torch.tensor(1.0),
    )
    brightness = []
    for angle in np.radians(np.arange(14.0, 28.0, 0.5)):
        sun = torch.tensor([math.cos(angle), math.sin(angle), 0.0], dtype=torch.float32)
        brightness.append(float(add_sun(black, rays, is_sky, sun, white).median()))
    changes = -np.diff(brightness)
    assert changes.min() >= 0 and changes.max() < 0.15 * brightness[0] and brightness[-1] == 0


def test_a_sign_in_front_of_the_sun_hides_only_part_of_the_glow():
    """The air around the sun still shines when something small passes in front of it."""
    torch = pytest.importorskip("torch")
    from smokedrive.weather.low_sun import add_sun

    half = math.radians(30.0)
    y, x = torch.meshgrid(torch.linspace(-half, half, 60), torch.linspace(-half, half, 100), indexing="ij")
    rays = torch.stack([torch.cos(y) * torch.cos(x), torch.cos(y) * torch.sin(x), -torch.sin(y)], -1).reshape(-1, 3)
    sun, black, white = torch.tensor([1.0, 0.0, 0.0]), torch.zeros(3, 60, 100), torch.tensor(1.0)
    free = torch.ones(len(rays), dtype=torch.bool)
    sign = torch.acos((rays @ sun).clamp(-1, 1)) > math.radians(2.0)
    in_the_open, behind_it = (float(add_sun(black, rays, is_sky, sun, white).median()) for is_sky in (free, sign))
    assert 0.4 * in_the_open < behind_it < in_the_open
