"""SimLingo (1B), a CARLA model.

Input: one front image, the speed and the next two points of a sparse route. Output: the path for the next 20 m, and
where the car is on it every 0.25 s for 2.5 s. SimLingo comments on what it does.

In CARLA's car frame y points right and the origin is the centre of the car.
"""

import os

import cv2
import numpy as np

from smokedrive.config import RunConfig
from smokedrive.drivers.policy import Observation, Plan, Policy, turned_by
from smokedrive.drivers.trajectories import distance_over_time, follow_path, with_height
from smokedrive.drivers.worker import ModelProcess
from smokedrive.models.carla import CENTRE, route_points
from smokedrive.paths import required_setting
from smokedrive.scenes.base import Scene

IMAGE_SIZE = (1024, 512)
REACHED = 7.5  # metres; a route point this close is done


class SimLingo(Policy):
    """Connects SimLingo to the simulation."""

    cameras = ["CAM_SL"]
    image_history = 1

    def __init__(self):
        """Start the model in its own environment."""
        repo = os.path.join(required_setting("SIMLINGO_ROOT"), "repo")
        self.model = ModelProcess(
            "smokedrive.models.simlingo.worker", required_setting("SIMLINGO_PYTHON"), [repo], folder=repo
        )

    def start(self, config: RunConfig, scene: Scene):
        """Lay out the route for a new run."""
        self.route = Route(scene)

    def plan(self, observation: Observation) -> Plan:
        """Ask SimLingo for a path and waypoints, and turn them into a plan."""
        _, image = observation.images["CAM_SL"][-1]
        result = self.model.plan(
            image=model_image(image),
            speed=observation.speed,
            target_points=self.route.next_points(observation) * [1.0, -1.0],
        )
        path, waypoints = result["path"] * [1.0, -1.0], result["waypoints"] * [1.0, -1.0]
        positions, yaw = plan_from(path, waypoints)
        notes = {"waypoints": result["waypoints"].tolist()}
        return Plan(with_height(positions), turned_by(yaw), result["comment"], raw=result["path"], notes=notes)

    def close(self):
        """Stop the model."""
        self.model.close()


class Route:
    """Hands out route points the way CARLA's leaderboard agents get them."""

    def __init__(self, scene: Scene):
        """Lay out the route points of a scene."""
        self.road = scene.road
        self.s, self.points = route_points(scene)
        self.reached = 0

    def next_points(self, observation: Observation) -> np.ndarray:
        """Get the next two route points."""
        centre = observation.to_world([[CENTRE, 0.0]])[0]
        ahead = self.points[self.reached + 1 : self.reached + 8]
        close = np.flatnonzero(np.hypot(*(ahead - centre).T) <= REACHED)
        if len(close):
            self.reached += close[-1] + 1
        # Unlike CARLA, also drop points that the car passed at a larger distance, so that it never has to turn round
        s, _ = self.road.project(*centre, s_hint=float(self.s[self.reached]), window=250.0)
        while self.reached + 1 < len(self.s) and self.s[self.reached + 1] < s:
            self.reached += 1
        following = np.minimum([self.reached + 1, self.reached + 2], len(self.points) - 1)
        return observation.to_car(self.points[following]) - [CENTRE, 0.0]


def model_image(image: np.ndarray) -> np.ndarray:
    """Cut the middle rows out of the image to get SimLingo's 2:1 format."""
    height, width = image.shape[:2]
    top = (height - width // 2) // 2
    return cv2.resize(image[top : top + width // 2], IMAGE_SIZE, interpolation=cv2.INTER_AREA)


def plan_from(path: np.ndarray, waypoints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Combine the path, which says where to drive, and the waypoints, which say how fast."""
    origin = [[0.0, 0.0]]
    travelled = distance_over_time(np.vstack([origin, waypoints]), spacing=0.25, last=2)
    beyond_path = np.linalg.norm(waypoints, axis=1) > np.linalg.norm(path[-1]) + 1.0
    points = np.vstack([origin, path, waypoints[beyond_path]])
    return follow_path(points + [CENTRE, 0.0], travelled, reference=CENTRE)
