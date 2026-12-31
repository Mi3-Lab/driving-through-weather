"""How each condition of the snow scenes looks and how slippery it is."""

import math
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class SnowCondition:
    """The state of road, sky and air in one condition.

    cover            what lies on the road: "tracks" (slush with bare wheel tracks), "packed" snow or "ice"
    grip_in_tracks   friction between tyres and road in the wheel tracks of both lanes
    grip_beside      the same beside them
    sky              image of the sky: "overcast", "whiteout" or "clear"
    sky_light        brightness of the sky, 1.0 is an overcast day
    low_sun          whether the sun stands low above the road
    visibility       how far one can see through the falling snow, in metres
    flakes           per cubic metre of air
    wind             in m/s, to the right of the road and along it
    fall_speed       of the flakes in m/s
    drift            density of the snow that blows over the ground, in 1/m
    dust             density of the snow that moving vehicles raise
    gusts            how much the visibility changes with the wind, 0..1
    brightness       what the automatic exposure of the camera aims for
    tint             colour of the snow in the air
    exposure_time    of the camera in seconds, which sets the length of the streaks that the flakes leave
    """

    cover: str
    grip_in_tracks: float
    grip_beside: float
    sky: str
    sky_light: float
    low_sun: bool
    visibility: float
    flakes: float
    wind: tuple[float, float]
    fall_speed: float
    drift: float
    dust: float
    gusts: float
    brightness: float
    tint: tuple[float, float, float]
    exposure_time: float

    def grip(self, lateral: float, lane_width: float) -> float:
        """Get the friction at an offset from the centre line of a road with two lanes."""
        beside_lane_centre = abs(abs(lateral) - lane_width / 2)
        return self.grip_in_tracks if beside_lane_centre < 1.25 else self.grip_beside


SNOWFALL = SnowCondition(
    cover="tracks",
    grip_in_tracks=0.40,
    grip_beside=0.28,
    sky="overcast",
    sky_light=1.0,
    low_sun=False,
    visibility=450.0,
    flakes=110.0,
    wind=(2.5, 1.0),
    fall_speed=1.3,
    drift=0.006,
    dust=0.9,
    gusts=0.15,
    brightness=0.40,
    tint=(0.95, 0.97, 1.0),
    exposure_time=0.0025,
)

SNOW_CONDITIONS = {
    # the same day and road as in the snowfall, but nothing in the air
    "clear": replace(SNOWFALL, visibility=math.inf, flakes=0.0, drift=0.0, dust=0.0),
    "overcast_snowfall": SNOWFALL,
    "whiteout_blowing": SnowCondition(
        cover="packed",
        grip_in_tracks=0.30,
        grip_beside=0.24,
        sky="whiteout",
        sky_light=1.15,
        low_sun=False,
        visibility=130.0,
        flakes=300.0,
        wind=(11.0, 0.0),
        fall_speed=1.1,
        drift=0.034,
        dust=1.3,
        gusts=0.30,
        brightness=0.46,
        tint=(0.97, 0.98, 1.0),
        exposure_time=0.0025,
    ),
    "ice_lowsun": SnowCondition(
        cover="ice",
        grip_in_tracks=0.16,
        grip_beside=0.30,
        sky="clear",
        sky_light=0.55,
        low_sun=True,
        visibility=math.inf,
        flakes=0.0,
        wind=(7.0, 0.0),
        fall_speed=0.3,
        drift=0.024,
        dust=0.9,
        gusts=0.0,
        brightness=0.36,
        tint=(1.0, 0.92, 0.80),
        exposure_time=0.003,
    ),
}
