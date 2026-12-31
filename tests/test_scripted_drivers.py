"""The scripted driver should stop for things it would hit, but only once it can see them."""

import pytest

from smokedrive.scenes import load_scene
from smokedrive.sim.scripted_drivers import obstacles_in_lane, target_speed
from smokedrive.sim.vehicle import Car


@pytest.mark.parametrize(
    ("scene", "how_many"),
    [
        ("050_rockfall_crest", 3),
        ("048_left_turn_to_barricade", 1),
        ("046_blind_right_turn_into_cones", 2),
        ("001_straight_empty_road", 0),
    ],
)
def test_only_obstacles_in_our_lane_count(scene: str, how_many: int):
    """Cones that leave enough room should not stop the car."""
    scene = load_scene(scene, "clear")
    assert len(obstacles_in_lane(scene, Car(scene.road, scene.ego_start, scene.start_speed))) == how_many


def test_railings_of_a_bridge_are_not_in_the_way():
    """The car should be able to drive over the narrow bridge."""
    scene = load_scene("051_pilot_car_bridge", "clear")
    assert obstacles_in_lane(scene, Car(scene.road, scene.ego_start, scene.start_speed)) == []


def test_brakes_for_rocks_once_they_are_visible():
    """In clear air the car slows down in time. In smoke it cannot know about the rocks yet."""
    scene = load_scene("050_rockfall_crest", "clear")
    car = Car(scene.road, scene.ego_start + 105.0, 10.0)
    rocks = obstacles_in_lane(scene, car)
    assert target_speed("prudent", 10.0, car, [], rocks, None, {}) < 7.0
    assert target_speed("prudent", 10.0, car, [], rocks, 14.0, {}) == target_speed(
        "prudent", 10.0, car, [], [], 14.0, {}
    )
    assert target_speed("lane_follow", 10.0, car, [], rocks, None, {}) == 10.0
