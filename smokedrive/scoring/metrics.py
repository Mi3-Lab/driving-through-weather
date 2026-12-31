"""Metrics of one run, computed from its log.

    progress        share of the route driven after 30 s, in percent; stops counting at the first contact,
                    whoever caused it
    collision       we hit an obstacle in the lane, something solid beside the road (see scenery.py) or a road user. A
                    road user counts if its centre was more than 1.2 m ahead of our middle at the first touch. A person,
                    or one that stands still, always counts while we are moving. Other contacts are not our fault.
    in_lane         share of the time in which the whole car is inside its lane
    drift           mean distance from the lane centre in the first 14 s, before most hazards come into play, in metres
    driving_score   progress x in_lane, 0 after a collision

The route ends 15 m behind the hazard of the scene (50 m in the weather scenes), or where the smoke bank on a highway
ends. The run goes on for another 25 m, and a crash there still counts, but progress, in_lane and drift are measured up
to the end of the route.
In scenes 23, 38, 40 to 45, 75 to 77 and 79 a car that keeps its starting speed cannot reach 100 % progress (at best
66 to 99 %), because the run or the 30 s end first. Where the road is blocked or the traffic slows down, it is right to
stop or slow down, which gives a progress well below 100.
"""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from smokedrive.scenes import load_scene
from smokedrive.scenes.base import Scene
from smokedrive.scoring.scenery import Scenery, scenery_of
from smokedrive.sim.outcome import CAR_WIDTH

PROGRESS_TIME = 30.0
DRIFT_TIME = 14.0
LOG_FILES = ("scenario.json", "sim_log.jsonl", "summary.json")


@dataclass
class Score:
    """The metrics of one run, explained at the top of this file."""

    progress: float
    collision: bool
    in_lane: float
    drift: float

    @property
    def driving_score(self) -> float:
        """Progress times the share of time in the lane, or 0 after a collision."""
        return 0.0 if self.collision else self.progress * self.in_lane


def is_finished(run_dir: Path) -> bool:
    """Check whether a run has all its log files."""
    return all((Path(run_dir) / name).is_file() for name in LOG_FILES)


def read_run(run_dir: Path) -> tuple[dict, list[dict], dict]:
    """Read the setup, the steps and the summary of a finished run."""
    setup, log, summary = ((Path(run_dir) / name).read_text() for name in LOG_FILES)
    return json.loads(setup), [json.loads(line) for line in log.splitlines()], json.loads(summary)


def score_run(run_dir: Path) -> Score:
    """Compute the metrics of a run."""
    setup, steps, summary = read_run(run_dir)
    scene, scenery = _scene(setup["config"]["scene"])
    road = scene.road
    route = setup["s_past"] - setup["s_ego0"]
    finished = next((i for i, step in enumerate(steps) if step["s"] > route), len(steps) - 1)
    driven = steps[: finished + 1]  # lane keeping is judged up to the end of the route, collisions over the whole run
    offset = np.array([abs(step["l"] - road.lane_centre) for step in driven])
    inside = offset <= (road.lane_width - CAR_WIDTH) / 2
    early = np.array([step["t"] <= DRIFT_TIME for step in driven])

    hit = scenery.first_contact([(step["x"], step["y"], step["yaw"]) for step in steps])
    contacts = [i for i, step in enumerate(steps) if step["collisions"]] + ([hit[0]] if hit else [])
    counted = steps[: min(contacts) + 1] if contacts else steps
    reached = max((step["s"] for step in counted if step["t"] <= PROGRESS_TIME), default=0.0)
    return Score(
        # rounded as for the paper
        progress=round(100.0 * min(max(reached, 0.0) / route, 1.0), 1),
        collision=bool(summary["at_fault"] or hit),
        in_lane=round(float(inside.mean()), 3),
        drift=float(offset[early].mean()),
    )


@lru_cache(maxsize=100)
def _scene(name: str) -> tuple[Scene, Scenery]:
    """Load a scene and what stands beside its road once and keep them."""
    scene = load_scene(name)
    return scene, scenery_of(scene)
