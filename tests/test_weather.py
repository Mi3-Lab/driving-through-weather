"""The weather scenes and what is drawn into their images. Families whose own rules differ have their own tests."""

import math

import numpy as np
import pytest

from smokedrive.scenes import conditions_of, load_scene, scene_table
from smokedrive.scenes.actors import ActorState
from smokedrive.scoring.scenery import scenery_of
from smokedrive.sim.vehicle import GRAVITY, Car

torch = pytest.importorskip("torch")

from smokedrive.rig import load_rig, pixel_rays  # noqa: E402
from smokedrive.weather import night  # noqa: E402
from smokedrive.weather.base import View, load_weather  # noqa: E402
from smokedrive.weather.conditions import WEATHER  # noqa: E402

FRONT, SHAPE = "camera_front_wide_120fov", (54, 96)
WEATHER_NAMES = [row["name"] for row in scene_table() if row["family"] in WEATHER]


def look_ahead(name: str, condition: str, distance: float = 60.0, seconds: float = 0.0) -> tuple:
    """Start the weather of a scene and look along the road at a dark wall."""
    scene = load_scene(name, condition)
    weather = load_weather(scene, condition, device="cpu")
    weather.start([0.0, 0.5, 0.86], [])
    car = Car(scene.road, scene.ego_start, scene.start_speed)
    weather.update(seconds, {"x": car.x, "y": car.y, "z": car.z, "yaw": car.yaw, "speed": car.speed})
    lens = load_rig()[FRONT]
    pose = car.matrix @ np.asarray(lens["T_sensor_rig"])
    rotation = torch.tensor(pose[:3, :3], dtype=torch.float32)
    rays = torch.as_tensor(pixel_rays(lens, SHAPE[1], SHAPE[0])) @ rotation.T
    rgb = np.full((*SHAPE, 3), 40, np.uint8)
    far = np.full(SHAPE, distance, np.float32)
    return weather, View(FRONT, lens, rgb, far, rays, pose[:3, 3].astype(np.float32), rotation, seconds)


@pytest.mark.parametrize("name", WEATHER_NAMES)
def test_scene_is_the_same_in_every_condition(name: str):
    """Weather changes how things look and how slippery the road is, not where anybody is."""
    scenes = [load_scene(name, condition) for condition in conditions_of(name)]
    for t in (0.0, 9.0, 18.0):
        places = [[(a.role, a.x, a.y, a.yaw) for a in scene.actors(t)] for scene in scenes]
        assert all(place == places[0] for place in places)
    assert len({scene.ego_start for scene in scenes}) == 1


@pytest.mark.parametrize("name", WEATHER_NAMES)
def test_finish_lies_behind_everybody_who_stands_there(name: str):
    """A run must not end before our car has reached what stands in its way, and there must be time to get there."""
    scene = load_scene(name)
    last_second = zip(scene.actors(scene.longest - 1.0), scene.actors(scene.longest))
    assert all(after.s + 12.0 < scene.finish_s for before, after in last_second if before.s == after.s)
    assert (scene.finish_s - scene.ego_start) / scene.start_speed < scene.longest


@pytest.mark.parametrize("name", WEATHER_NAMES)
def test_our_lane_is_free_at_the_start(name: str):
    """At the start the car is on the road and touches nothing beside it."""
    scene = load_scene(name)
    x, y, _, yaw = (float(value) for value in scene.road.lane_pose(scene.ego_start))
    assert scene.on_road[0] < scene.road.lane_centre < scene.on_road[1]
    assert scenery_of(scene).first_contact([(x, y, yaw)]) is None


@pytest.mark.parametrize("name", WEATHER_NAMES)
def test_every_condition_can_be_drawn(name: str):
    """Each condition should give an image without holes that can go through the camera model."""
    for condition in conditions_of(name):
        weather, view = look_ahead(name, condition)
        linear = weather.compose(view)
        assert linear.shape == (3, *SHAPE) and bool(torch.isfinite(linear).all())
        assert weather.make_camera(SHAPE)(linear).shape == (*SHAPE, 3)


def test_points_are_projected_to_the_pixel_they_were_seen_in():
    """Rays through pixels and the projection of world points should be the inverse of each other, for both lenses."""
    for name in (FRONT, "CAM_F0"):
        lens = load_rig()[name]
        width, height = (size // 20 for size in lens["resolution"])
        rays = torch.as_tensor(pixel_rays(lens, width, height))
        flat = np.ones((height, width), np.float32)
        view = View(name, lens, None, flat, rays, np.zeros(3, np.float32), torch.eye(3), 0.0)
        points = rays[5::9, 7::11].reshape(-1, 3) * 25.0
        column, row, distance, visible = view.project(points)
        rows, columns = np.mgrid[5:height:9, 7:width:11]
        visible = visible.numpy()
        assert visible.mean() > 0.5
        assert column.numpy()[visible] == pytest.approx(columns.ravel()[visible], abs=0.1)
        assert row.numpy()[visible] == pytest.approx(rows.ravel()[visible], abs=0.1)
        assert distance.numpy() == pytest.approx(25.0, abs=1e-3)


def test_car_slides_on_when_the_road_is_slippery():
    """On ice the car cannot brake as hard as the controller wants."""
    scene = load_scene("090_stalled_car_past_bend", "ice_lowsun")
    grip = scene.grip(scene.road.lane_centre)
    wanted = {"x": 1.0, "y": 0.0, "yaw": 0.0, "v": 9.4}
    for limit, speed in ((None, 9.4), (grip, 10.0 - 0.1 * grip * GRAVITY)):
        car = Car(scene.road, scene.ego_start, 10.0)
        car.x, car.y, car.yaw = 0.0, 0.0, 0.0
        car.move_to(wanted, limit)
        assert car.speed == pytest.approx(speed)
        assert car.slid == (limit is not None)


@pytest.mark.parametrize(
    ("name", "condition", "distances"),
    [
        ("094_stalled_car_oncoming", "whiteout_blowing", (20.0, 60.0, 150.0)),
        ("087_person_crossing", "rain_day", (20.0, 150.0, 600.0)),
    ],
)
def test_snow_and_rain_hide_far_things_more(name: str, condition: str, distances: tuple):
    """Less light should come through from further away, and none should be lost in clear weather."""
    shares = []
    for distance in distances:
        weather, view = look_ahead(name, condition, distance)
        weather.compose(view)
        shares.append(float(weather.transmission.median()))
    assert shares[0] > shares[1] > shares[2]
    weather, view = look_ahead(name, "clear")
    assert weather.compose(view).numpy() == pytest.approx((40 / 255) ** 2.2)
    assert weather.visibility(0.0) == math.inf


def test_lamps_at_night_are_where_the_cars_are():
    """The pixels of a lamp should be found when it is on, and not when something is in front of it."""
    lamp = {"role": "other", "name": "tail", "position": (-2.0, 0.0, 0.9), "radius": 0.16}
    actor = ActorState("other", "sedan", x=32.0, y=0.0, z=0.0, yaw=0.0, s=32.0, lateral=0.0, lights={"tail": True})
    across = torch.linspace(0.05, -0.05, 41)
    rays = torch.stack(torch.meshgrid(across, across, indexing="ij"), -1)
    rays = torch.nn.functional.normalize(torch.cat([torch.ones(41, 41, 1), rays.flip(-1)], -1), dim=-1)
    eye = torch.tensor([0.0, 0.0, 0.9])
    lamps = night.lit_lamps([lamp], [actor])
    share, colour = night.lamp_pixels(lamps, eye, rays, torch.full((41, 41), 29.8))
    assert share[20, 20] == 1.0 and share[0, 0] == 0.0
    assert colour[20, 20].tolist() == pytest.approx(night.LAMP_COLOURS["tail"])
    assert night.lamp_pixels(lamps, eye, rays, torch.full((41, 41), 10.0))[0].max() == 0.0
    actor.lights["tail"] = False
    assert len(night.lit_lamps([lamp], [actor])) == 0
