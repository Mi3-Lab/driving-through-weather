"""Score finished runs and compare them.

python score.py runs                         score all runs in the --out folder of run.py
python score.py runs --csv my_scores.csv     also save the metrics of each run
python score.py my_scores.csv                compare runs that were scored before
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from smokedrive.scoring.metrics import is_finished, score_run
from smokedrive.scoring.tables import print_comparison, read_scores, write_scores


def main():
    """Read the command line, score the runs and print the results."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="folder with runs, or a CSV file of scored runs")
    parser.add_argument("--csv", type=Path, help="write the metrics of each run to this file")
    args = parser.parse_args()
    scores = read_scores(args.source) if args.source.suffix == ".csv" else score_folder(args.source)
    if not scores:
        sys.exit(f"no finished runs in {args.source}")
    if args.csv:
        write_scores(args.csv, scores)
    print_scores(scores)
    print_comparison(scores)


def score_folder(folder: Path) -> dict:
    """Score every finished run in a folder."""
    runs = [summary.parent for summary in sorted(folder.glob("*/*/*/summary.json")) if is_finished(summary.parent)]
    with ProcessPoolExecutor() as pool:
        return dict(zip(map(run_key, runs), pool.map(score_run, runs, chunksize=4)))


def run_key(run: Path) -> tuple:
    """Get driver, condition, scene and seed of a run from its folder name."""
    driver, scene = run.parts[-3:-1]
    condition, seed = run.name.rsplit("_s", 1)
    return driver, condition, scene, int(seed)


def print_scores(scores: dict):
    """Print one line per run, or only the number of runs if there are too many."""
    if len(scores) > 60:
        print(f"{len(scores)} runs")
        return
    width = max(len(scene) for _, _, scene, _ in scores)
    print(
        f"{'driver':20} {'scene':{width}} {'condition':18} seed  progress  in lane  drift m  collision  driving score"
    )
    for (driver, condition, scene, seed), score in sorted(scores.items()):
        print(
            f"{driver:20} {scene:{width}} {condition:18} {seed:4}  {score.progress:8.1f}  {score.in_lane:7.2f}  "
            f"{score.drift:7.2f}  {'yes' if score.collision else 'no':>9}  {score.driving_score:13.1f}"
        )


if __name__ == "__main__":
    main()
