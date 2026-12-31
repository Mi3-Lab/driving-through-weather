"""What the scenes on the desert interstate and the farm road have in common."""

from dataclasses import dataclass

import numpy as np

from smokedrive.scenes.actors import ActorState, place
from smokedrive.scenes.base import RoadsideRail
from smokedrive.scenes.open_country_road import OpenRoad, ValleyRoad
from smokedrive.scenes.weather_scene import WeatherScene, WeatherScript

SIGN_POST_RADIUS = 0.07


@dataclass(frozen=True)
class Air:
    """The light and the air of a condition.

    sun_height, sun_direction   in degrees; the direction is to the left of the road ahead
    sun_brightness, sun_colour  of the sun light in the simulator
    sky_brightness              share of the usual brightness of the sky light
    film_iso                    fixed sensitivity of the images
    medium                      None, "dust" or "fog"
    visibility                  how far one can see in the medium, in metres
    glare                       how much the sun blinds the camera, 0 to 1
    night                       whether it is dark, so that the lamps light the road
    """

    sun_height: float
    sun_direction: float
    sun_brightness: float
    sun_colour: tuple[float, float, float]
    sky_brightness: float
    film_iso: float
    medium: str | None = None
    visibility: float = float("inf")
    glare: float = 0.0
    night: bool = False


_NIGHT = Air(40.0, 200.0, 0.0, (0.6, 0.7, 1.0), 0.0, 110.0, night=True)
AIR = {
    "clear": Air(38.0, 115.0, 2200.0, (1.0, 0.97, 0.92), 1.0, 100.0, glare=0.25),
    "glare": Air(4.5, 2.0, 1500.0, (1.0, 0.78, 0.56), 0.8, 240.0, glare=1.0),
    "night": _NIGHT,
    "dust": Air(38.0, 78.0, 2200.0, (1.0, 0.96, 0.90), 1.0, 100.0, "dust", 28.0, 0.2),
    "fog": Air(14.0, 60.0, 2200.0, (1.0, 0.95, 0.88), 1.0, 100.0, "fog", 45.0),
    "night_fog": Air(40.0, 200.0, 0.0, (0.6, 0.7, 1.0), 0.0, 110.0, "fog", 50.0, night=True),
}


class OpenScene(WeatherScene):
    """A scene on the desert interstate or the farm road.

    Our car starts `approach` metres before the scene. Its clock `tau` is 0 when a car that keeps the starting speed
    reaches the start of the scene, and negative before that.
    """

    weather = "dust_fog_glare"

    def __init__(
        self,
        name: str,
        script: WeatherScript,
        road: OpenRoad,
        condition: str,
        speed: float,
        approach: float,
        on_road: tuple[float, float],
        give_up: tuple[float, float],
    ):
        """Set up a scene."""
        super().__init__(name, script, road, road.name, speed, approach, on_road, give_up)
        self.condition, self.air = condition, AIR[condition]
        self.lamps_on = condition not in ("clear", "glare")
        self.posts = self._sign_posts()
        if isinstance(road, ValleyRoad):
            bridge = np.abs(road.s - road.canal) <= road.parapet_length
            self.rails = tuple(RoadsideRail("parapet", side * road.parapet, 0.15, bridge) for side in (-1.0, 1.0))

    def _sign_posts(self) -> np.ndarray:
        """Get place and radius of the posts that carry the signs."""
        rows = []
        for sign in self.road.signs(self.scene_start):
            x, y, _, _ = self.road.pose(sign.s, sign.lateral)
            rows.append((float(x), float(y), SIGN_POST_RADIUS))
        return np.array(rows).reshape(-1, 3)

    def actors(self, t: float) -> list[ActorState]:
        """List all road users at a given time."""
        return self.script.actors(self, self.clock(t))

    def put(self, role: str, model: str, s: float, lateral: float, facing: float = 0.0, **lights: bool) -> ActorState:
        """Place a road user; `s` is in metres past the start of the scene."""
        return place(self.road, role, model, self.scene_start + s, lateral, facing, lights)

    @property
    def running(self) -> dict[str, bool]:
        """Get the lamps of a car that just drives along."""
        return {"head": self.lamps_on, "tail": self.lamps_on}


def red_beacon(tau: float) -> bool:
    """Tell whether the red light of an emergency vehicle is on."""
    return max(0.0, tau) % 0.5 < 0.25
