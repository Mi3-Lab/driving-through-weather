"""Puts the world, the road users and the cameras together and renders one step at a time."""

import numpy as np
import omni.replicator.core as rep
from isaacsim import SimulationApp

from smokedrive.config import FRONT_CAMERA, STEP, RunConfig
from smokedrive.rig import load_rig
from smokedrive.scenes.actors import ActorState
from smokedrive.scenes.base import Scene
from smokedrive.sim.cameras import CameraRig
from smokedrive.sim.render_settings import restore_settings
from smokedrive.sim.road_users import RoadUsers
from smokedrive.sim.vehicle import Car
from smokedrive.sim.worlds import open_world


class Renderer:
    """The world, the road users and the cameras of one run."""

    def __init__(self, app: SimulationApp, scene: Scene, config: RunConfig):
        """Build the scene."""
        self.world = open_world(app, scene, config)
        self.road_users = RoadUsers(self.world.stage, scene, app.update, self.world.lamp_brightness)
        self.footprints = self.road_users.footprints
        self.cameras = CameraRig(self.world.stage, load_rig(), config.cameras, config.width, config.height)
        self.world.finish(self.road_users)
        self.sun_direction = self.world.daylight.sun_direction.tolist()
        self.lamps = self.world.lamps
        self.exposure_chosen = False

    def render(self, t: float, car: Car, actors: list[ActorState]) -> dict:
        """Render the images of this moment, without smoke or weather."""
        self.world.animate(t, car)
        self.road_users.update(actors)
        self.cameras.move_to(car.matrix)
        self.draw()
        if restore_settings():
            self.draw()
        if not self.exposure_chosen:
            self.world.adjust_exposure(self.look)
            self.exposure_chosen = True
        return self.cameras.read()

    def draw(self):
        """Let the renderer draw the stage as it is now."""
        rep.orchestrator.step(rt_subframes=self.world.render_passes, delta_time=STEP)

    def look(self, times: int) -> np.ndarray:
        """Render the same moment again a few times and get the front image."""
        for _ in range(times):
            self.draw()
        return self.cameras.image(FRONT_CAMERA)

    def set_daylight(self, reply: dict):
        """Dim sun and sky as the smoke requires."""
        self.world.daylight.set(reply["sunlight"], reply["sun_spread"])
