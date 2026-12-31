"""Contacts with things beside the road, and tables from a few made-up scores."""

import math
from pathlib import Path

import pytest

from smokedrive.scenes import load_scene
from smokedrive.scoring.metrics import Score
from smokedrive.scoring.scenery import scenery_of
from smokedrive.scoring.tables import change_in_percent, compare, print_comparison, read_scores, write_scores

SCORES = {
    ("model", "clear", "002_straight_stalled_car", 0): Score(progress=100.0, collision=False, in_lane=1.0, drift=0.2),
    ("model", "clear", "002_straight_stalled_car", 1): Score(progress=80.0, collision=False, in_lane=0.5, drift=0.4),
    ("model", "smoke", "002_straight_stalled_car", 0): Score(progress=50.0, collision=True, in_lane=0.5, drift=1.2),
    ("model", "25m", "sharp_curve", 0): Score(progress=60.0, collision=False, in_lane=1.0, drift=0.3),
}


def test_only_runs_driven_both_ways_count():
    """Seed 1 has no smoke run, so it should be left out."""
    row = compare(SCORES, ("model", "clear"), ("model", "smoke"))
    assert row["runs"] == 1
    assert row["progress"] == (100.0, 50.0)
    assert row["collisions"] == (0, 1)


def test_nothing_to_compare():
    """Without matching runs there is no comparison."""
    assert compare(SCORES, ("model", "clear"), ("model", "25m")) is None


def test_change_in_percent():
    """The change should be relative to the first value, and nan if that is 0."""
    assert change_in_percent(0.2, 0.3) == pytest.approx(50.0)
    assert math.isnan(change_in_percent(0.0, 10.0))


def test_print_comparison(capsys: pytest.CaptureFixture):
    """Only conditions that were also driven in clear air should be printed."""
    print_comparison(SCORES)
    printed = capsys.readouterr().out
    assert "model, smoke" in printed
    assert "model, 25m" not in printed


def test_scores_survive_saving(tmp_path: Path):
    """Scores should be the same after saving and reading them."""
    write_scores(tmp_path / "scores.csv", SCORES)
    assert read_scores(tmp_path / "scores.csv") == SCORES


@pytest.mark.parametrize(
    ("name", "ahead", "lateral", "expected"),
    [
        ("025_stalled_car_interstate", 150.0, None, None),
        ("025_stalled_car_interstate", 150.0, -21.0, "guardrail"),
        ("025_stalled_car_interstate", 250.0, -21.0, None),
        ("029_car_ahead_brakes_city_freeway", 150.0, 0.5, "barrier"),
        ("029_car_ahead_brakes_city_freeway", 150.0, -17.0, "wall"),
        ("024_stalled_car_six_lanes", 760.0, -18.8, "column"),
        ("002_straight_stalled_car", 50.0, None, None),
        ("019_right_turn_into_stalled_car", 30.0, None, None),
        ("019_right_turn_into_stalled_car", 20.0, -4.6, "parked car"),
        ("019_right_turn_into_stalled_car", 20.0, -10.5, "building"),
        ("050_rockfall_crest", 60.0, None, None),
        ("050_rockfall_crest", 60.0, -5.6, "guardrail"),
        ("051_pilot_car_bridge", 60.0, -5.6, "guardrail"),
        ("051_pilot_car_bridge", 75.0, -5.6, None),
    ],
)
def test_contacts_beside_the_road(name: str, ahead: float, lateral: float | None, expected: str | None):
    """A car in its lane should touch nothing, and one beside the road should touch what stands there."""
    scene = load_scene(name)
    offset = scene.road.lane_centre if lateral is None else lateral
    x, y, _, yaw = (float(value) for value in scene.road.pose(scene.ego_start + ahead, offset))
    contact = scenery_of(scene).first_contact([(x, y, yaw)])
    assert (contact[1] if contact else None) == expected
