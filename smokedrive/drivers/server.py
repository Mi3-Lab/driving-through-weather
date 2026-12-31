"""The driver process of a run.

For every step it adds the smoke or the weather to the clean images, applies the camera model (in clear air too, so
that both conditions differ only by that), measures the visibility, asks the model for a plan and lets the controller
track it.
"""

import json
import os
import time
from collections import deque

import numpy as np
import torch
from PIL import Image

from smokedrive import connection
from smokedrive.config import FRONT_CAMERA, VISIBLE_SHARE, RunConfig
from smokedrive.drivers.policy import Observation, Plan, Policy
from smokedrive.drivers.registry import DRIVERS
from smokedrive.imaging import srgb_to_linear
from smokedrive.rig import load_rig, pixel_rays
from smokedrive.scenes import load_scene
from smokedrive.smoke import scene_smoke
from smokedrive.smoke.camera import Camera
from smokedrive.smoke.field import LevelField, SmokeField
from smokedrive.weather.base import View, Weather, load_weather

VIDEO_SIZE = (960, 540)
ROUTE_LENGTH, ROUTE_SPACING = 80.0, 2.0  # metres


class DriverServer:
    """Everything the driver process does during a run."""

    def __init__(self, config: RunConfig, policy: Policy | None = None, device: str = "cuda"):
        """Set up the smoke or weather, the cameras, the controller and the log."""
        self.config, self.policy, self.device = config, policy, torch.device(device)
        self.scene = load_scene(config.scene, config.condition)
        self.rig = load_rig()
        self.smoke = self.weather = None
        if self.scene.weather:
            self.weather = load_weather(self.scene, config.condition, config.seed, device)
        else:
            self.smoke = scene_smoke.make(self.scene, config.condition, config.look, config.seed, device=device)
        if policy:
            not_rendered = set(policy.cameras) - set(config.cameras)
            if not_rendered:
                raise ValueError(f"{config.driver} needs {not_rendered}; add them to its line in drivers/registry.py")
        self.controller = None
        if policy and config.controller == "mpc":
            from smokedrive.drivers.controller import MpcController  # needs AlpaSim

            self.controller = MpcController(config.path("controller_log.csv"))
        self.rays, self.cameras = {}, {}
        history = policy.image_history if policy else 1
        self.images = {name: deque(maxlen=history) for name in config.cameras}
        self.frame_dir = config.path("frames")
        self.frame_dir.mkdir(exist_ok=True)
        self.log = open(config.path("driver_log.jsonl"), "w")
        self.step_number = 0
        if policy:
            policy.start(config, self.scene)

    def handle(self, message: dict) -> dict:
        """Answer one message of the simulator."""
        if message["cmd"] == "start":
            self.sun_direction = message["sun_direction"]
            if self.weather:
                self.weather.start(self.sun_direction, message["lamps"])
            return {}
        return self.step(message)

    def step(self, message: dict) -> dict:
        """Do one step: add the smoke or weather, measure the visibility, ask the model and follow its plan."""
        started = time.time()
        t, car, warm_up = message["t"], message["car"], message.get("warm_up", False)
        sunlight, sun_spread = 1.0, 1.0
        if self.smoke:
            sunlight = self.smoke.update(t, car)
            sun_spread = self.smoke.sun_spread(t, car)
        if self.weather:
            sunlight = self.weather.update(t, car)
        for name, frame in message["frames"].items():
            image = self.camera_image(name, frame, t)
            if warm_up:
                continue
            self.images[name].append((message["poses"][-1][0], image))
            if name in self.config.video_cameras:
                file = self.frame_dir / f"{name}_{self.step_number:04d}.jpg"
                Image.fromarray(image).resize(VIDEO_SIZE).save(file, quality=90)

        visibility, transmission = self.measure_visibility(t, message)
        plan = self.make_plan(message) if message["plan"] else None
        next_state = None
        if self.controller and plan:
            next_state = self.controller.advance(message["poses"], car["speed"], plan)
        reply = {
            "visibility": self.air.visibility(t) if self.air else None,
            "measured_visibility": visibility,
            "transmission": transmission,
            "sunlight": sunlight,
            "sun_spread": sun_spread,
            "plan": plan.positions.tolist() if plan else None,
            "next_state": next_state,
            "reasoning": plan.reasoning if plan else "",
            "seconds": time.time() - started,
        }
        if not warm_up:
            self.write_log(t, car, reply, plan)
            self.step_number += 1
        return reply

    # ---- images ----

    def camera_image(self, name: str, frame: dict, t: float) -> np.ndarray:
        """Make the image the way the car's camera would deliver it, with the smoke or weather of this run."""
        height, width = frame["distance"].shape
        if name not in self.cameras:
            rays = pixel_rays(self.rig[name], width, height)
            self.rays[name] = torch.as_tensor(rays, device=self.device)
            self.cameras[name] = self.make_camera((height, width))
        if not self.smoke and not self.weather:
            return self.cameras[name](srgb_to_linear(frame["rgb"], self.device).T.reshape(3, height, width))
        pose = torch.as_tensor(frame["pose"].astype(np.float32), device=self.device)
        directions = (self.rays[name].reshape(-1, 3) @ pose[:3, :3].T).reshape(height, width, 3)
        origin = pose[:3, 3].cpu().numpy()
        distance = frame["distance"].astype(np.float32)
        if self.weather:
            view = View(name, self.rig[name], frame["rgb"], distance, directions, origin, pose[:3, :3], t)
            linear = self.weather.compose(view)
        else:
            linear = self.smoke.compose(frame["rgb"], distance, directions, origin, t, self.sun_direction)
        return self.cameras[name](linear)

    def make_camera(self, shape: tuple[int, int]) -> Camera:
        """Create the model of one camera."""
        if self.weather:
            return self.weather.make_camera(shape)
        condition, seed = self.config.condition, self.config.seed
        return scene_smoke.make_camera(self.scene, condition, shape, self.smoke, seed=seed, device=self.device)

    # ---- measurements ----

    @property
    def air(self) -> LevelField | SmokeField | Weather | None:
        """Get what is in the air between us and the others, or None if the air is clear."""
        if self.config.condition == "clear":
            return None
        return self.weather or self.smoke.field

    def measure_visibility(self, t: float, message: dict) -> tuple[float | None, dict]:
        """Measure how far you can see along our lane, up to 400 m, and how visible each road user is."""
        if not self.air:
            return None, {}
        eye = message["frames"][FRONT_CAMERA]["pose"][:3, 3]
        s, _ = self.scene.road.project(message["car"]["x"], message["car"]["y"])
        x, y, z, _ = self.scene.road.lane_pose(s + np.arange(2.0, 402.0, 2.0))
        share, distance = self.air.transmission_to(eye, np.stack([x, y, z + 1.0], 1), t)
        hidden = np.flatnonzero(share < VISIBLE_SHARE)
        visibility = float(distance[hidden[0]]) if len(hidden) else None

        actors = message["actors"]
        if not actors:
            return visibility, {}
        centres = [[a["x"], a["y"], a["z"] + 1.0] for a in actors]
        share, distance = self.air.transmission_to(eye, centres, t)
        return visibility, {a["role"]: (float(share[k]), float(distance[k])) for k, a in enumerate(actors)}

    # ---- planning ----

    def make_plan(self, message: dict) -> Plan | None:
        """Ask the model for a plan, once it has enough images."""
        images = {name: list(self.images[name]) for name in self.policy.cameras}
        if any(len(history) < self.policy.image_history for history in images.values()):
            return None
        car = message["car"]
        observation = Observation(
            step=self.step_number,
            images=images,
            poses=message["poses"],
            x=car["x"],
            y=car["y"],
            yaw=car["yaw"],
            speed=car["speed"],
            route=None,
            seed=message["seed"],
        )
        s, _ = self.scene.road.project(car["x"], car["y"])
        x, y, _, _ = self.scene.road.lane_pose(s + np.arange(0.0, ROUTE_LENGTH, ROUTE_SPACING))
        observation.route = observation.to_car(np.stack([x, y], 1))
        observation.in_turn = self.scene.road.in_turn(s)
        plan = self.policy.plan(observation)
        if not isinstance(plan, Plan):
            raise TypeError(f"the plan method of a model has to return a Plan, not a {type(plan).__name__}")
        return plan

    def write_log(self, t: float, car: dict, reply: dict, plan: Plan | None):
        """Add one line to driver_log.jsonl."""
        entry = {"i": self.step_number, "t": t, "ego": car, "control": reply["next_state"], "seconds": reply["seconds"]}
        if plan:
            raw = plan.raw if plan.raw is not None else plan.positions
            entry.update(
                reasoning=plan.reasoning,
                plan=np.round(plan.positions[:, :2], 3).tolist(),
                raw_plan=np.round(raw, 3).tolist(),
                **plan.notes,
            )
        self.log.write(json.dumps(entry, default=lambda value: value.tolist()) + "\n")  # numpy numbers in notes
        self.log.flush()


def main(run_dir: str):
    """Load the model and answer the simulator until the run is over."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    config = RunConfig.load(run_dir)
    policy = DRIVERS[config.driver].load() if config.driver in DRIVERS else None
    server = DriverServer(config, policy)
    print("ready, waiting for the simulator", flush=True)
    try:
        connection.serve(config, server.handle)
    finally:
        if policy:
            policy.close()
