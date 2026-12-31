"""What every scene in weather has, on each of its six roads."""

from collections.abc import Callable
from dataclasses import dataclass

from smokedrive.scenes.actors import Track
from smokedrive.scenes.base import Scene
from smokedrive.scenes.road import Road

FINISH_AFTER = 50.0  # metres past the event, where our car has passed everybody


@dataclass(frozen=True)
class WeatherScript:
    """One scene in weather.

    start    where the scene starts along the road
    hazard   where its event is, in metres past the start
    actors   the others: a tuple of Track on the snowy roads, else a function that lists them at a given time
    """

    title: str
    start: float
    hazard: float
    actors: Callable | tuple[Track, ...]


class WeatherScene(Scene):
    """A scene in weather. Our car starts `approach` metres before the start of the scene."""

    longest = 30.0

    def __init__(
        self,
        name: str,
        script: WeatherScript,
        road: Road,
        family: str,
        speed: float,
        approach: float,
        on_road: tuple[float, float],
        give_up: tuple[float, float],
    ):
        """Set up a scene. `speed` is our speed at the start, in m/s."""
        self.name, self.script, self.road, self.family = name, script, road, family
        self.start_speed, self.approach = speed, approach
        self.scene_start = script.start
        self.ego_start = script.start - approach
        self.hazard_s = script.start + script.hazard
        self.finish_s = self.hazard_s + FINISH_AFTER
        self.on_road, self.give_up = on_road, give_up

    def clock(self, t: float) -> float:
        """Get the time of the others: 0 when a car that keeps the starting speed reaches the start of the scene."""
        return t - self.approach / self.start_speed
