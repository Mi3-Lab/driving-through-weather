import math

import numpy as np
import pytest

from smokedrive.scenes import desert, load_scene, valley
from smokedrive.scenes.open_country_road import DesertRoad, ValleyRoad
from smokedrive.scenes.weather_scene import FINISH_AFTER
from smokedrive.sim.vehicle import Car

SCENES = [*desert.SCENES, *valley.SCENES]


@pytest.mark.parametrize("name", SCENES)
def test_finish_is_always_as_far_behind_the_hazard(name: str):
    """The same distance in every scene makes their progress comparable."""
    scene = load_scene(name)
    assert scene.finish_s - scene.hazard_s == FINISH_AFTER


@pytest.mark.parametrize("road", [DesertRoad(), ValleyRoad()], ids=lambda road: road.name)
def test_ground_beside_the_road_is_found_again(road):
    """Points beside the road should be projected to where they are, many at once as one at a time."""
    s, lateral = np.array([200.0, 1500.0, 2900.0]), np.array([-30.0, 5.0, 60.0])
    x, y, _, _ = road.pose(s, lateral)
    found_s, found_lateral, away = road.project_many(x, y)
    assert found_s == pytest.approx(s, abs=0.5)
    assert found_lateral == pytest.approx(lateral, abs=0.5)
    assert away == pytest.approx(np.abs(lateral), abs=0.5)


def test_bridge_crosses_a_canal():
    """The farm road goes over water: beside the bridge the ground lies far below the road."""
    road = ValleyRoad()
    x, y, z, _ = road.pose(road.canal, 20.0)
    assert float(road.ground_z(x, y)) < float(z) - 2.0
    assert road.surface_z(*(float(v) for v in road.pose(road.canal, 0.0)[:2])) == pytest.approx(float(z), abs=0.2)


def start_weather(name: str, condition: str):
    """Start the weather of a scene and get the camera position at the start."""
    pytest.importorskip("torch")  # here, so that the tests of the roads above also run without it
    from smokedrive.weather.base import load_weather

    scene = load_scene(name, condition)
    weather = load_weather(scene, condition, device="cpu")
    weather.start([0.0, 0.5, 0.86], [])
    car = Car(scene.road, scene.ego_start, scene.start_speed)
    state = {"x": car.x, "y": car.y, "z": car.z, "yaw": car.yaw, "speed": car.speed}
    return scene, weather, state, np.array([car.x, car.y, car.z + 1.5])


def test_fog_hides_far_things():
    """Less light should come through fog from further away, and none should be lost on a clear day."""
    scene, weather, car, eye = start_weather("102_stalled_car", "fog")
    weather.update(0.0, car)
    points = np.stack([scene.road.pose(scene.ego_start + d, -1.7)[:3] for d in (10.0, 40.0, 120.0)])
    share, distance = weather.transmission_to(eye, points + [0.0, 0.0, 1.0], 0.0)
    assert share[0] > share[1] > share[2] and share[2] < 0.01
    assert distance == pytest.approx([10.0, 40.0, 120.0], abs=1.0)
    _, clear, car, eye = start_weather("102_stalled_car", "clear")
    clear.update(0.0, car)
    assert clear.transmission_to(eye, points, 0.0)[0] == pytest.approx(1.0)
    assert clear.visibility(0.0) == math.inf


def test_dust_wall_arrives_and_takes_the_sun():
    """The dust wall moves towards the car, so sunlight on it is full at first and nearly gone later."""
    scene, weather, car, _ = start_weather("098_stalled_car", "dust")
    before = weather.update(0.0, car)
    x, y, z, _ = (float(value) for value in scene.road.lane_pose(scene.hazard_s + 100.0))
    after = weather.update(20.0, {**car, "x": x, "y": y, "z": z})
    assert before > 0.8 and after < 0.2
