"""The scenes on the two rain roads."""

import numpy as np
import pytest

from smokedrive.scenes import city_rain, forest, load_scene
from smokedrive.scenes.actors import PERSON

NAMES = [*forest.SCENES, *city_rain.SCENES]


@pytest.mark.parametrize("name", NAMES)
def test_moving_cars_have_their_lamps_on_in_the_rain_only(name: str):
    """On a dry day the others drive without lights; hazard lights and beacons are on in any weather."""
    dry, wet = load_scene(name, "clear").actors(4.0), load_scene(name, "rain_day").actors(4.0)
    for before, after in zip(dry, wet):
        assert (before.role, before.x, before.y) == (after.role, after.x, after.y)
        if before.model != PERSON:
            assert before.lights.keys() == after.lights.keys()
            assert all(after.lights[lamp] or not on for lamp, on in before.lights.items())


def test_the_street_has_poles_beside_it_and_the_forest_a_guardrail():
    """What a car can drive into beside the road is known without the simulator."""
    street = load_scene("088_stalled_car_in_traffic")
    offsets = [abs(street.road.project(x, y)[1]) for x, y, _ in street.posts]
    assert len(offsets) > 20 and min(offsets) > street.on_road[1]
    highway = load_scene("085_stalled_car_on_curve")
    (rail,) = highway.rails
    assert rail.offset < highway.on_road[0] and np.asarray(rail.where).any()


def test_night_exposure_is_fixed():
    """At night the camera keeps its exposure, so that a dark image stays dark."""
    pytest.importorskip("torch")
    from test_weather import SHAPE, look_ahead

    weather, _ = look_ahead("082_lead_brakes_hard", "rain_night")
    camera = weather.make_camera(SHAPE)
    assert camera.gain_range[0] == camera.gain_range[1]
