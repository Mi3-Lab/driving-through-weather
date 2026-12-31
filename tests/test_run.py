from dataclasses import replace
from pathlib import Path

import pytest

import run
import score
from smokedrive.config import RunConfig


def finished(folder: Path, config: RunConfig) -> RunConfig:
    """Make a folder look like a finished run with these settings."""
    config = replace(config, run_dir=str(folder))
    folder.mkdir()
    config.save()
    (folder / "summary.json").write_text("{}")
    return config


def test_finished_run_with_the_same_settings_is_skipped(tmp_path: Path):
    """Repeating a command should not drive again."""
    config = finished(tmp_path / "run", RunConfig("", "002_straight_stalled_car"))
    assert run.execute(config)


@pytest.mark.parametrize("changes", [{"look": "paper"}, {"controller": "bicycle"}, {"duration": 10.0}])
def test_finished_run_with_other_settings_stops(tmp_path: Path, changes: dict):
    """A run made with other settings must not be taken for the one that was asked for."""
    config = finished(tmp_path / "run", RunConfig("", "002_straight_stalled_car"))
    with pytest.raises(SystemExit, match="other settings"):
        run.execute(replace(config, **changes))
    assert (tmp_path / "run" / "summary.json").exists()


def test_finished_run_without_settings_stops(tmp_path: Path):
    """A folder whose settings are unknown is not reused either."""
    config = finished(tmp_path / "run", RunConfig("", "002_straight_stalled_car"))
    (tmp_path / "run" / "run.json").unlink()
    with pytest.raises(SystemExit, match="other settings"):
        run.execute(config)


def command(monkeypatch: pytest.MonkeyPatch, *words: str):
    """Pretend that run.py was called with these words and read them."""
    monkeypatch.setattr("sys.argv", ["run.py", *words])
    return run.parse_arguments()


@pytest.mark.parametrize(
    ("scenes", "message"), [(["199"], "unknown scene '199'"), (["all", "02"], "alone"), (["paper", "19"], "alone")]
)
def test_wrong_scene_gives_one_line(monkeypatch, capsys, scenes: list, message: str):
    """A mistake in the scene should end in a message, not in a traceback."""
    with pytest.raises(SystemExit):
        command(monkeypatch, "--scene", *scenes)
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("environment", "driver", "message"),
    [
        ({"ISAAC_PYTHON": "/nowhere/python.sh"}, "prudent", "does not exist"),
        ({"CUDA_VISIBLE_DEVICES": ""}, "prudent", "no GPU is visible"),
        ({"CUDA_VISIBLE_DEVICES": "GPU-1a2b"}, "prudent", "by number"),
        ({}, "autovla", "AUTOVLA_PYTHON is not set"),
    ],
)
def test_missing_things_are_noticed_before_the_first_run(monkeypatch, environment: dict, driver: str, message: str):
    """What every run would fail on is checked once, at the start."""
    monkeypatch.setenv("ISAAC_PYTHON", "/bin/sh")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("AUTOVLA_PYTHON", raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit, match=message):
        run.check_settings(command(monkeypatch, "--driver", driver))


@pytest.mark.parametrize("folder", ["empty", "missing"])
def test_scoring_nothing_says_so(monkeypatch, tmp_path: Path, folder: str):
    """A folder without finished runs should not give an empty table."""
    (tmp_path / "empty").mkdir()
    monkeypatch.setattr("sys.argv", ["score.py", str(tmp_path / folder)])
    with pytest.raises(SystemExit, match="no finished runs"):
        score.main()
