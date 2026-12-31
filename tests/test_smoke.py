import numpy as np
import pytest

torch = pytest.importorskip("torch")

from smokedrive.scenes import load_scene  # noqa: E402
from smokedrive.smoke import scene_smoke  # noqa: E402
from smokedrive.smoke.camera import Camera  # noqa: E402

SUN = np.array([0.0, 0.5, 0.86])


@pytest.fixture(scope="module")
def smoke() -> tuple:
    """Make the smoke of one scene, and a point to look from."""
    scene = load_scene("007_stalled_car_angled")
    smoke = scene_smoke.make(scene, "smoke", look="paper", device="cpu")
    x, y, z, yaw = (float(value) for value in scene.road.lane_pose(scene.scene_start))
    smoke.update(10.0, {"x": x, "y": y, "z": z, "yaw": yaw})
    return smoke, np.array([x, y, z + 1.5])


def test_farther_objects_are_hidden_more(smoke: tuple):
    """The farther away something is, the less you should see of it."""
    smoke, eye = smoke
    points = eye + np.array([[5.0, 0.0, 0.0], [30.0, 0.0, 0.0], [80.0, 0.0, 0.0]])
    share, distance = smoke.field.transmission_to(eye, points, 10.0)
    assert distance == pytest.approx([5.0, 30.0, 80.0], abs=1e-3)
    assert share[0] > share[1] > share[2]


def test_image_keeps_its_size_and_loses_contrast(smoke: tuple):
    """Black and white stripes should look much greyer in smoke."""
    smoke, eye = smoke
    height, width = 27, 48
    rgb = np.zeros((height, width, 3), np.uint8)
    rgb[:, ::2] = 255
    directions = torch.zeros(height, width, 3)
    directions[..., 0] = 1.0
    linear = smoke.compose(rgb, np.full((height, width), 60.0, np.float32), directions, eye, 10.0, SUN)
    image = Camera((height, width), seed=0, device="cpu")(linear)
    assert image.shape == (height, width, 3)
    assert image.std() < 0.5 * rgb.std()
