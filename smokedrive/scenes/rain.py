"""What the scenes on the two rain roads have in common."""

from smokedrive.scenes.actors import ActorState, blinking, place
from smokedrive.scenes.rain_road import RainRoad
from smokedrive.scenes.weather_scene import WeatherScene, WeatherScript
from smokedrive.weather.rain_conditions import rain_condition

BUILT_BEHIND, BUILT_FOR, BUILT_AHEAD = 60.0, 22.0, 260.0  # the stretch that is built: metres, seconds, metres


class Moment:
    """One moment of a scene, from which the scripts place the others.

    t         seconds since our car, at its starting speed, reached the start of the scene; negative before that
    arrival   the t at which it then reaches the event
    blink     whether blinking lamps are on
    """

    def __init__(self, scene: "RainScene", t: float):
        """Remember the scene and the time."""
        self.scene = scene
        self.t = scene.clock(t)
        self.arrival = scene.script.hazard / scene.start_speed
        self.blink = blinking(self.t)

    def lamps(self, brake: bool = False) -> dict:
        """Get head and tail lamps that are on, and brake lamps."""
        # These are on in every condition, also in dry weather, when `driving` cars have theirs off.
        return {"head": True, "tail": True, "brake": brake, "hazard": False}

    @property
    def driving(self) -> dict:
        """The lamps of a car that just drives along: on in the rain, off when it is dry."""
        on = self.scene.weather_condition.lamps
        return {"head": on, "tail": on, "brake": False, "hazard": False}

    @property
    def stranded(self) -> dict:
        """The lamps of a car that stands with its hazard lights on."""
        return {"head": False, "tail": True, "brake": False, "hazard": self.blink}

    @property
    def emergency(self) -> dict:
        """The lamps of a fire engine with its beacons on."""
        return {"red": self.blink, "head": True, "tail": True}

    def put(
        self, role: str, model: str, s: float, lateral: float, facing: float = 0.0, lights: dict | None = None
    ) -> ActorState:
        """Place a road user `s` metres past the start of the scene."""
        road = self.scene.road
        s = float(min(max(self.scene.scene_start + s, road.s[0] + 2.0), road.s[-1] - 2.0))
        return place(road, role, model, s, lateral, facing, dict(lights or {}))


class RainScene(WeatherScene):
    """A scene on a rain road, in one condition."""

    weather = "rain"

    def __init__(
        self,
        name: str,
        script: WeatherScript,
        road: RainRoad,
        condition: str,
        family: str,
        speed: float,
        approach: float,
        give_up: float,
    ):
        """Set up a scene. `give_up` is how far from the centre line a run ends."""
        on_road = (-road.paved, road.paved)
        super().__init__(name, script, road, family, speed, approach, on_road, (-give_up, give_up))
        self.weather_condition = rain_condition(condition, road.name)
        self.built = (self.ego_start - BUILT_BEHIND, self.ego_start + speed * BUILT_FOR + BUILT_AHEAD)

    def actors(self, t: float) -> list[ActorState]:
        """List all road users at a given time."""
        return self.script.actors(Moment(self, t))
