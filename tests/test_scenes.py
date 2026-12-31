import importlib
import json
import math

import numpy as np
import pytest

from smokedrive.paths import DATA
from smokedrive.scenes import conditions_of, load_scene, scene_name, scene_table
from smokedrive.scenes.actors import PERSON


def test_paper_has_18_scenes():
    """The benchmark of the paper has 18 scenes."""
    assert sum(row["paper"] == "yes" for row in scene_table()) == 18


def test_every_scene_has_one_line_in_the_list():
    """Names and numbers are used once, and a scene of a table that is missing in data/scenes.csv cannot be run."""
    table = scene_table()
    assert len({row["name"] for row in table}) == len(table) == len({int(row["number"]) for row in table})
    assert all(row["name"].startswith(f"{int(row['number']):03d}_") for row in table)
    listed = {(row["family"], row["name"]) for row in table}
    for family in {row["family"] for row in table}:
        scenes = importlib.import_module(f"smokedrive.scenes.{family}").SCENES
        assert {(family, name) for name in scenes} <= listed


def test_numbers_in_the_tables_match_the_list():
    """Highway and country scenes give their number again, where it shapes the land and the plants."""
    for row in scene_table():
        if row["family"] in ("highway", "country"):
            scene = load_scene(row["name"])
            assert scene.script.number == int(row["number"]), row["name"]
            assert row["family"] == "highway" or scene.road.number == int(row["number"]), row["name"]


def test_scenes_load_by_number():
    for number in ("02", "24", "81"):
        assert load_scene(number).name == load_scene(scene_name(number)).name


def test_scenes_are_found_by_name_and_number():
    """A scene can be given as "2", "02" or by its name."""
    assert scene_name("2") == scene_name("02") == scene_name("002_straight_stalled_car") == "002_straight_stalled_car"
    with pytest.raises(ValueError):
        scene_name("no_such_scene")


def test_every_scene_has_clear_and_its_own_conditions():
    """Smoke scenes have smoke, weather scenes have weather, and all can be driven in clear air."""
    assert all(conditions_of(row["name"])[0] == "clear" for row in scene_table())
    assert "150m" in conditions_of("002_straight_stalled_car") and "150m" not in conditions_of("90")
    assert conditions_of("90") == ("clear", "overcast_snowfall", "whiteout_blowing", "ice_lowsun")


@pytest.mark.parametrize("name", [row["name"] for row in scene_table()])
def test_every_vehicle_has_a_3d_model(name: str):
    """The simulator can only show vehicles that are in data/vehicles.json."""
    known = {PERSON, *json.loads((DATA / "vehicles.json").read_text())}
    for condition in conditions_of(name):
        scene = load_scene(name, condition)
        assert {actor.model for t in range(0, 45, 5) for actor in scene.actors(t)} <= known


@pytest.mark.parametrize("name", [row["name"] for row in scene_table()])
def test_road_users_move_smoothly(name: str):
    """Nobody should jump from one place to another."""
    scene = load_scene(name)
    before = {}
    for t in np.arange(0.0, 45.0, 0.1):
        for actor in scene.actors(t):
            assert all(math.isfinite(value) for value in (actor.x, actor.y, actor.z, actor.yaw))
            if actor.role in before:
                x, y = before[actor.role]
                assert math.hypot(actor.x - x, actor.y - y) < 4.0, "faster than 40 m/s"
            before[actor.role] = actor.x, actor.y


def test_projecting_a_road_point_gives_its_coordinates():
    """Going from road to world coordinates and back should give the same point."""
    road = load_scene("003_left_curve_stalled_car").road
    for s, lateral in ((500.0, -1.8), (2400.0, 1.8), (3000.0, 0.0)):
        x, y, _, _ = road.pose(s, lateral)
        assert road.project(x, y) == pytest.approx((s, lateral), abs=0.1)
