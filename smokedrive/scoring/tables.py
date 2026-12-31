"""Compare scored runs in clear air and in smoke or weather (see score.py)."""

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from smokedrive.scoring.metrics import Score

COLUMNS = ("driver", "condition", "scene", "seed", "progress", "collision", "in_lane", "drift", "driving_score")


def write_scores(path: Path, scores: dict):
    """Save scores to a CSV file."""
    with open(path, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(COLUMNS)
        for (driver, condition, scene, seed), score in sorted(scores.items()):
            numbers = (score.progress, int(score.collision), score.in_lane, score.drift, score.driving_score)
            writer.writerow([driver, condition, scene, seed, *(f"{n:.6g}" for n in numbers)])


def read_scores(path: Path) -> dict:
    """Read scores from a CSV file."""
    scores = {}
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            key = (row["driver"], row["condition"], row["scene"], int(row["seed"]))
            scores[key] = Score(
                float(row["progress"]), row["collision"] == "1", float(row["in_lane"]), float(row["drift"])
            )
    return scores


def compare(scores: dict, first: tuple, second: tuple) -> dict | None:
    """Average the scenes and seeds that were driven in both groups, each given as (driver, condition)."""
    groups = defaultdict(dict)
    for (*group, scene, seed), score in scores.items():
        groups[tuple(group)][scene, seed] = score
    common = sorted(groups[first].keys() & groups[second].keys())
    if not common:
        return None
    before, after = [[groups[group][key] for key in common] for group in (first, second)]
    row = {"runs": len(common), "collisions": tuple(sum(run.collision for run in runs) for runs in (before, after))}
    for name in ("progress", "drift", "driving_score"):
        row[name] = tuple(float(np.mean([getattr(run, name) for run in runs])) for runs in (before, after))
    return row


def print_comparison(scores: dict):
    """Print how each driver does in clear air and in smoke, leaving out drivers without matching runs."""
    rows = {}
    for driver, condition in sorted({key[:2] for key in scores}):
        row = compare(scores, (driver, "clear"), (driver, condition))
        if condition != "clear" and row:
            rows[f"{driver}, {condition}"] = row
    if not rows:
        return
    print("\nClear air -> smoke or weather")
    print(f"  {'':34} {'runs':>4}  {'progress %':>22}  {'collisions':>10}  {'drift m':>22}  {'driving score':>22}")
    for label, row in rows.items():
        collisions = "{} -> {}".format(*row["collisions"])
        print(
            f"  {label:34} {row['runs']:4}  {_cell(*row['progress'], 1)}  {collisions:>10}  "
            f"{_cell(*row['drift'], 2)}  {_cell(*row['driving_score'], 1)}"
        )


def _cell(before: float, after: float, digits: int) -> str:
    """Format two values and the change between them."""
    change = change_in_percent(before, after)
    percent = "n/a" if math.isnan(change) else f"{change:+.0f}%"
    return f"{before:.{digits}f} -> {after:.{digits}f} ({percent})".rjust(22)


def change_in_percent(before: float, after: float) -> float:
    """Get the change in percent, or nan if the first value is 0."""
    return 100.0 * (after - before) / before if before else math.nan
