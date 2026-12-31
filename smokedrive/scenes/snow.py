"""What the scenes on the two snowy roads have in common."""

from smokedrive.scenes.actors import ActorState
from smokedrive.scenes.snow_road import SnowRoad
from smokedrive.scenes.weather_scene import WeatherScene, WeatherScript
from smokedrive.weather.snow_conditions import SNOW_CONDITIONS

APPROACH = 120.0  # metres that we drive before the others start to move


class SnowScene(WeatherScene):
    """A scene on a snowy road, with the road surface of a condition."""

    weather = "snow"

    def __init__(self, name: str, script: WeatherScript, road: SnowRoad, speed: float, give_up: float, condition: str):
        """Set up a scene. `give_up` is how far from the centre line a run ends."""
        on_road = (-road.paved, road.paved)
        super().__init__(name, script, road, road.name, speed, APPROACH, on_road, (-give_up, give_up))
        self.surface = SNOW_CONDITIONS[condition]

    def actors(self, t: float) -> list[ActorState]:
        """List all road users at a given time."""
        t = max(self.clock(t), 0.0)
        return [track.state(self.road, self.scene_start, t) for track in self.script.actors]

    def grip(self, lateral: float) -> float:
        """Get the friction on the snow or ice at an offset from the centre line."""
        return self.surface.grip(lateral, self.road.lane_width)
