"""The driving scenes: roads, scripted road users and smoke, as plain functions of time.

Nothing in here needs a GPU or Isaac Sim. The simulator, the driver process and the scorer all build the same scene
object from the same name, so they always agree on where everything is.
"""

import csv
import importlib
from typing import TYPE_CHECKING

from smokedrive.paths import DATA
from smokedrive.smoke.levels import CONDITIONS
from smokedrive.weather.conditions import WEATHER

if TYPE_CHECKING:
    from smokedrive.scenes.base import Scene


def scene_table() -> list[dict]:
    """Read the table of all scenes in data/scenes.csv."""
    with open(DATA / "scenes.csv", newline="") as file:
        return list(csv.DictReader(file))


def scene_name(name_or_number: str) -> str:
    """Look up a scene by its name or number, for example "002_straight_stalled_car" or "2"."""
    return _row(name_or_number)["name"]


def conditions_of(name_or_number: str) -> tuple[str, ...]:
    """List the conditions in which a scene can be driven."""
    family = _row(name_or_number)["family"]
    return ("clear", *WEATHER[family]) if family in WEATHER else CONDITIONS


def _row(name_or_number: str) -> dict:
    """Find the row of a scene in the table."""
    for row in scene_table():
        if name_or_number == row["name"] or name_or_number.lstrip("0") == row["number"]:
            return row
    raise ValueError(f"unknown scene {name_or_number!r}; run `python run.py --list` to see all of them")


def load_scene(name: str, condition: str = "clear") -> "Scene":
    """Create a scene from its name or number."""
    row = _row(name)
    return importlib.import_module(f"smokedrive.scenes.{row['family']}").load(row["name"], condition)
