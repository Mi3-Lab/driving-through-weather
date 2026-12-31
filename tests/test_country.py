"""Tests for the scenes on the country road."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from smokedrive.scenes import load_scene
from smokedrive.sim.outcome import Outcome


def contacts(name: str, s: float, lateral: float) -> list[str]:
    """Put our car somewhere on the road and list the things that it touches."""
    scene = load_scene(name)
    x, y, _, yaw = (float(value) for value in scene.road.pose(s, lateral))
    car = SimpleNamespace(x=x, y=y, yaw=yaw, s=s, lateral=lateral)
    return [event["role"] for event in Outcome(scene, {}).contacts(0.0, car, [])]


@pytest.mark.parametrize(("name", "s"), [("049_work_zone_merge", 100.0), ("050_rockfall_crest", 117.0)])
def test_only_our_lane_is_blocked(name: str, s: float):
    """Our lane should be blocked, and the other one free."""
    assert contacts(name, s, -1.8)
    assert not contacts(name, s, 2.2)


def test_bridge_has_room_for_one_car():
    """A car in the middle of the bridge should fit between the railings, and one in the right lane should not."""
    assert not contacts("051_pilot_car_bridge", 100.0, 0.0)
    assert contacts("051_pilot_car_bridge", 100.0, -1.8) == ["right_railing"]


def test_pilot_car_stops_before_the_queue():
    """The pilot car should stop in time and never jump."""
    scene = load_scene("051_pilot_car_bridge")
    positions = [scene.actors(t)[0].s for t in np.arange(0.0, 45.0, 0.1)]
    waiting = scene.actors(45.0)[1].s
    assert np.diff(positions).min() >= 0.0
    assert np.diff(positions).max() < 0.51
    assert waiting - positions[-1] > 10.0


def test_crest_hides_the_rocks():
    """The road should rise and fall by 4 m, and bend to the left."""
    road = load_scene("050_rockfall_crest").road
    assert float(road.centre_line(120.0)[2]) == pytest.approx(4.0, abs=0.01)
    assert float(road.centre_line(300.0 * math.pi / 2)[0]) == pytest.approx(300.0, abs=0.01)


def test_smoke_begins_at_the_front():
    """At the "50m_wall" level the air should be nearly clear at the start, and thick behind the front."""
    pytest.importorskip("torch")
    from smokedrive.smoke import scene_smoke

    scene = load_scene("049_work_zone_merge")
    smoke = scene_smoke.make(scene, "50m_wall", device="cpu")
    seen = []
    for s in (0.0, 120.0):
        x, y, z, yaw = (float(value) for value in scene.road.lane_pose(s))
        sunlight = smoke.update(0.0, {"x": x, "y": y, "z": z, "yaw": yaw, "speed": 10.0})
        ahead = np.array([[x + 30.0, y, 1.5]])
        seen.append((float(smoke.field.transmission_to(np.array([x, y, 1.5]), ahead, 0.0)[0][0]), sunlight))
    (before, light_before), (inside, light_inside) = seen
    assert before > 0.7
    assert inside < 0.2
    assert light_before > light_inside
