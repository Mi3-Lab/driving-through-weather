import json
from pathlib import Path

import pytest

from smokedrive.scenes import load_scene
from smokedrive.scoring.metrics import Score, score_run


def run_folder(folder: Path, ahead: list, offsets: list, contact_at: int | None = None, at_fault: bool = True) -> Path:
    """Write the logs of a made-up run: metres driven and offset from the lane centre at each step of 1 s."""
    scene = load_scene("001_straight_empty_road")
    steps = []
    for i, (s, offset) in enumerate(zip(ahead, offsets)):
        lateral = scene.road.lane_centre + offset
        x, y, _, yaw = (float(v) for v in scene.road.pose(scene.ego_start + s, lateral))
        touches = [{"role": "car", "at_fault": at_fault}] if i == contact_at else []
        steps.append({"t": float(i), "x": x, "y": y, "yaw": yaw, "s": s, "l": lateral, "collisions": touches})
    setup = {
        "config": {"scene": "001_straight_empty_road"},
        "s_ego0": scene.ego_start,
        "s_past": scene.ego_start + 100.0,
    }
    (folder / "scenario.json").write_text(json.dumps(setup))
    (folder / "sim_log.jsonl").write_text("".join(json.dumps(step) + "\n" for step in steps))
    (folder / "summary.json").write_text(json.dumps({"at_fault": contact_at is not None and at_fault}))
    return folder


def test_progress_and_lane_keeping(tmp_path: Path):
    """Half of the route, with one of four steps outside the lane."""
    score = score_run(run_folder(tmp_path, [0.0, 20.0, 40.0, 50.0], [0.0, 0.0, 1.5, 0.0]))
    assert score == Score(progress=50.0, collision=False, in_lane=0.75, drift=pytest.approx(0.375, abs=1e-3))


def test_a_contact_stops_progress(tmp_path: Path):
    """What is driven after a contact does not count, whoever caused it."""
    score = score_run(run_folder(tmp_path, [0.0, 30.0, 60.0], [0.0] * 3, contact_at=1, at_fault=False))
    assert score.progress == 30.0 and not score.collision


def test_behind_the_finish_line_only_collisions_count(tmp_path: Path):
    """Leaving the lane behind the finish line changes nothing, but a crash there does."""
    ahead, offsets = [0.0, 50.0, 101.0, 110.0, 120.0], [0.0, 0.0, 0.0, 1.5, 1.5]
    (tmp_path / "clean").mkdir()
    (tmp_path / "crash").mkdir()
    clean = score_run(run_folder(tmp_path / "clean", ahead, offsets))
    assert clean == Score(progress=100.0, collision=False, in_lane=1.0, drift=pytest.approx(0.0, abs=1e-3))
    crash = score_run(run_folder(tmp_path / "crash", ahead, offsets, contact_at=4))
    assert crash.collision and crash.driving_score == 0.0 and crash.progress == 100.0
