import pytest

import run
from smokedrive.scenes import scene_table


def test_groups_of_scenes():
    """The groups "paper" and "all" contain no weather scenes, which have a group of their own."""
    numbers = {row["name"]: int(row["number"]) for row in scene_table()}
    smoke = {numbers[name] for name in run.expand_scenes(["all"])}
    weather = {numbers[name] for name in run.expand_scenes(["weather"])}
    assert len(run.expand_scenes(["paper"])) == 18
    assert set(range(1, 81)) <= smoke and set(range(81, 107)) <= weather
    assert not smoke & weather and smoke | weather == set(numbers.values())


def test_condition_that_a_scene_does_not_have(monkeypatch):
    """Asking for smoke on the snowy road should end with a message that names the right conditions."""
    monkeypatch.setattr("sys.argv", ["run.py", "--scene", "90", "--condition", "smoke"])
    with pytest.raises(SystemExit, match="only: clear overcast_snowfall whiteout_blowing ice_lowsun"):
        run.parse_arguments()


def test_all_conditions_of_a_scene():
    """The word "all" stands for every condition of the scene in question."""
    assert run.expand_conditions(["all"], "090_stalled_car_past_bend")[-1] == "ice_lowsun"
    assert "150m" in run.expand_conditions(["all"], "002_straight_stalled_car")
