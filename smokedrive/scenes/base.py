"""What every scene has, whatever road it is on."""

import math
from dataclasses import dataclass

import numpy as np

from smokedrive.scenes.actors import ActorState, Obstacle
from smokedrive.scenes.road import Road
from smokedrive.scenes.timing import build_up, thickening

BANK_LENGTH, BANK_EDGE = 180.0, 15.0  # a smoke bank on the mountain or in the city, in metres


@dataclass(frozen=True)
class SceneSmoke:
    """The smoke that belongs to a scene.

    style  "bank"     clear air, then a wall of smoke across the road, 180 m long
           "gradual"  even smoke that thickens over 9 s
           "patchy"   uneven smoke from the start
           "even"     even smoke from the start
    """

    style: str
    visibility: float


@dataclass(frozen=True)
class RoadsideRail:
    """A guardrail, wall or barrier along the road.

    offset      from the centre line, positive to the left
    thickness   from the middle outwards
    where       at which points of the road it stands, or None for all of them
    """

    name: str
    offset: float
    thickness: float
    where: np.ndarray | None = None


class Scene:
    """One scene: a road, where our car starts and ends, and who else is there.

    family       kind of road: "mountain", "city", "highway" or "country" for the smoke scenes, "forest", "city_rain",
                 "alpine", "prairie", "desert" or "valley" for the weather scenes; picks the world and the scoring
    weather      None, or the module in weather/ that draws the weather of the scene
    ego_start    where our car starts, in metres along the road
    hazard_s     where the event of the scene is
    finish_s     where the route ends; a run goes on a little behind it, see sim/outcome.py
    on_road      offsets from the centre line, right and left, between which our car is on the road
    give_up      the same, but a run ends when our car has been outside of them for 2 s
    longest      a run never takes longer than this, in seconds
    stop_after   a run ends when our car has stood still for this many seconds
    obstacles    things in our way that do not move, such as cones
    rails        in weather scenes, solid things along the road
    posts        in weather scenes, round solid things near the road such as poles: x, y and radius (N, 3)
    """

    family: str
    weather: str | None = None
    name: str
    road: Road
    start_speed: float
    ego_start: float
    hazard_s: float
    finish_s: float
    on_road: tuple[float, float]
    give_up: tuple[float, float]
    longest: float = 45.0
    stop_after: float = 8.0
    obstacles: tuple[Obstacle, ...] = ()
    rails: tuple[RoadsideRail, ...] = ()
    posts: np.ndarray = np.zeros((0, 3))

    def actors(self, t: float) -> list[ActorState]:
        """List all road users at a given time."""
        raise NotImplementedError

    def grip(self, lateral: float) -> float | None:
        """Get the friction between tyres and road at an offset from the centre line, or None if it is always enough."""
        return None


class SmokeScene(Scene):
    """A mountain or city scene, whose smoke is spread over the air or is a bank across the road.

    clock_offset   when the clock of gradual smoke starts, in seconds
    bank_from      where a smoke bank starts, in metres along the road

    Each method takes a smoke, or uses the scene's own.
    """

    clock_offset: float = 0.0
    bank_from: float

    def even_visibility(self, t: float, smoke: SceneSmoke | None = None) -> float:
        """Get the visibility of the even smoke in metres, which is infinite in scenes with a smoke bank."""
        smoke = smoke or self.script.smoke
        if smoke.style == "bank":
            return math.inf
        if smoke.style == "gradual":
            return thickening(smoke.visibility, t - self.clock_offset)
        return smoke.visibility

    def smoke_overhead(self, t: float, smoke: SceneSmoke | None = None) -> float:
        """Get how much of the smoke high above the road has arrived (0 to 1)."""
        smoke = smoke or self.script.smoke
        return build_up(t - self.clock_offset) if smoke.style == "gradual" else 1.0

    def smoke_bank(self, smoke: SceneSmoke | None = None, edge: float = BANK_EDGE) -> dict | None:
        """Describe the smoke bank as the space between two planes across the road."""
        smoke = smoke or self.script.smoke
        if smoke.style != "bank":
            return None
        return self.road.bank_between(self.bank_from, self.bank_from + BANK_LENGTH, smoke.visibility, edge)
