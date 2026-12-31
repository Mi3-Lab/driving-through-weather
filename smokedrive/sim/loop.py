"""The closed loop: render what the cameras see, ask the driver, move the car, repeat every 0.1 s.

The driver runs in a second process (drivers/server.py) that also adds the smoke or weather to the images. Each step the
simulator sends it the clean images with their distances, and receives the driver's plan and what the smoke does to the
daylight.

Written to the run folder: scenario.json (the setup), sim_log.jsonl (one line per step) and summary.json (the end; it
only exists if the run finished).
"""

import json
import math
import os
import time
from collections import deque
from dataclasses import asdict
from typing import TYPE_CHECKING

from smokedrive.config import STEP, RunConfig
from smokedrive.connection import DriverConnection
from smokedrive.scenes import load_scene
from smokedrive.scenes.actors import ActorState
from smokedrive.scenes.base import Scene
from smokedrive.sim import scripted_drivers
from smokedrive.sim.outcome import Outcome
from smokedrive.sim.vehicle import Car, quaternion

if TYPE_CHECKING:
    from isaacsim import SimulationApp

# Models need a history of images and poses. Until then the car keeps to its lane at the starting speed.
FIRST_PLAN_AT = 1.65
POSE_HISTORY = 20
CLOCK_START = 10.0  # timestamps begin at 10 s, so that none is negative


def run(app: "SimulationApp", config: RunConfig):
    """Drive one scene from start to finish."""
    from smokedrive.sim.renderer import Renderer  # needs a running Isaac Sim

    scene = load_scene(config.scene, config.condition)
    renderer = Renderer(app, scene, config)
    write_setup(config, scene)
    driver = DriverConnection(config)
    driver.request({"cmd": "start", "sun_direction": renderer.sun_direction, "lamps": renderer.lamps})

    car = Car(scene.road, scene.ego_start, scene.start_speed)
    obstacles = scripted_drivers.obstacles_in_lane(scene, car)
    outcome = Outcome(scene, renderer.footprints)
    poses = deque(maxlen=POSE_HISTORY)
    model_drives = config.driver not in scripted_drivers.SCRIPTED_DRIVERS
    started = time.time()

    with open(config.path("sim_log.jsonl"), "w") as log:
        for step in range(round(min(config.duration, scene.longest) / STEP) + 1):
            t = step * STEP
            actors = scene.actors(t)
            car.settle()
            poses.append((round((t + CLOCK_START) * 1e6), car.x, car.y, car.z, *quaternion(car.matrix[:3, :3])))
            request = {
                "cmd": "step",
                "t": t,
                "car": {"x": car.x, "y": car.y, "z": car.z, "yaw": car.yaw, "speed": car.speed},
                "actors": [{"role": a.role, "x": a.x, "y": a.y, "z": a.z} for a in actors],
                "poses": list(poses),
                "plan": model_drives and t >= FIRST_PLAN_AT,
                "seed": config.seed * 100000 + step,
            }
            if step == 0 and config.look == "dataset" and not scene.weather:
                # The smoke only dims the daylight from the second image on. Render the first one twice, so that the
                # video does not start with a flash.
                reply = driver.request(
                    {**request, "frames": renderer.render(t, car, actors), "warm_up": True, "plan": False}
                )
                renderer.set_daylight(reply)
            reply = driver.request({**request, "frames": renderer.render(t, car, actors)})
            renderer.set_daylight(reply)

            contacts = outcome.contacts(t, car, actors)
            log.write(json.dumps(log_entry(step, t, scene, car, actors, reply, contacts, outcome)) + "\n")
            log.flush()
            if step % 10 == 0:
                print_progress(t, scene, car, reply, outcome)
            if outcome.is_over(t, car):
                break

            if reply["plan"]:
                car.follow(reply["plan"])
            if reply["next_state"]:
                car.move_to(reply["next_state"], scene.grip(car.lateral))
            else:
                script = "lane_follow" if model_drives else config.driver
                sight = reply["measured_visibility"], reply["transmission"]
                car.drive(scripted_drivers.target_speed(script, scene.start_speed, car, actors, obstacles, *sight))
    driver.close()
    summary = {
        "collisions": outcome.collisions,
        "at_fault": any(c["at_fault"] for c in outcome.collisions.values()),
        "distance_m": float(car.s - scene.ego_start),
        "steps": step + 1,
        "wall_s": time.time() - started,
    }
    config.path("summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("finished:", summary)


def write_setup(config: RunConfig, scene: Scene):
    """Write scenario.json with the settings and the length of the route."""
    setup = {"config": asdict(config), "s_ego0": scene.ego_start, "s_hazard": scene.hazard_s, "s_past": scene.finish_s}
    config.path("scenario.json").write_text(json.dumps(setup, indent=1) + "\n")


def log_entry(
    step: int,
    t: float,
    scene: Scene,
    car: Car,
    actors: list[ActorState],
    reply: dict,
    contacts: list,
    outcome: Outcome,
) -> dict:
    """One line of sim_log.jsonl.

    i, t                step number and time
    x, y, z, yaw, v     our car in the world, v is its speed
    s, l                distance along the road since the start, and offset from the centre line (left is positive)
    V, V_meas           visibility of the even smoke, and as measured along our lane from the front camera
    off_road            whether the car has left the road
    slid                whether the road was too slippery for the last step that the controller had planned
    collisions          road users that touch our car now
    reasoning           what the model says about its plan
    sun_T               share of the sunlight that gets through the smoke
    actors_T            for each road user, the share of light that gets through the smoke, and its distance
    actors              for each road user, [s, l]
    driver_s            seconds the driver process needed for this step
    """
    visibility = reply["visibility"]
    return {
        "i": step,
        "t": round(t, 2),
        "x": car.x,
        "y": car.y,
        "z": car.z,
        "yaw": car.yaw,
        "v": car.speed,
        "s": car.s - scene.ego_start,
        "l": car.lateral,
        "V": visibility if visibility is not None and math.isfinite(visibility) else None,
        "V_meas": reply["measured_visibility"],
        "off_road": outcome.off_road(car),
        "slid": car.slid,
        "collisions": contacts,
        "reasoning": reply["reasoning"],
        "sun_T": reply["sunlight"],
        "actors_T": reply["transmission"],
        "actors": {a.role: [a.s - scene.ego_start, a.lateral] for a in actors},
        "driver_s": reply["seconds"],
    }


def print_progress(t: float, scene: Scene, car: Car, reply: dict, outcome: Outcome):
    """Print one line about how the drive is going."""
    print(
        f"t={t:5.1f}s  s={car.s - scene.ego_start:6.1f}m  lateral={car.lateral:+.2f}m  {car.speed * 2.237:4.1f}mph  "
        f"hit={list(outcome.collisions)}  {reply['reasoning'][:90]}"
    )


def main(run_dir: str):
    """Start Isaac Sim, do the run and shut it down again."""
    from isaacsim import SimulationApp

    gpu = int(os.environ.get("SMOKEDRIVE_GPU", "0"))
    app = SimulationApp(
        {
            "headless": True,
            "renderer": "RaytracedLighting",
            "anti_aliasing": 3,
            "multi_gpu": False,
            "active_gpu": gpu,
            "physics_gpu": gpu,
            "width": 640,
            "height": 360,
        }
    )
    run(app, RunConfig.load(run_dir))
    app.close()
