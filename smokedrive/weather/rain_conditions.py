"""How each condition of the rain scenes looks, which the simulator and the weather share.

Light units: the brightness of the sky is in cd/m2, so that lamps and lit windows can be given on the same scale. The
camera makes up for dusk and night with its sensitivity, so lamps that hardly show by day light up the road at night.
"""

from dataclasses import dataclass, replace

LINEAR_ABOVE = 100  # camera sensitivity above which it is night
HEADLIGHTS_OF_RAIN = ((3.75, 0.72, 0.68), (3.75, -0.72, 0.68))  # places on our car


@dataclass(frozen=True)
class RainCondition:
    """The state of road, sky and air in one condition.

    sky            image of the sky: "overcast_day", "overcast_dusk", "night_rural" or "night_urban"
    sky_brightness at the zenith, in cd/m2
    sensitivity    of the camera, 1 is an overcast day
    rate           of the rain in mm per hour
    visibility     how far one can see through rain and spray, in metres
    exposure_time  of the camera in seconds: sets motion blur, and the length of the streaks within 1/120 to 1/80 s
    lamps          whether the others drive with their lights on
    our_headlights share of the brightness of our headlights
    street_lamps   share of the brightness of the street lamps
    windows        how bright lit windows and shop signs are
    wind           in m/s, along x and y of the world
    spray          how much water the wheels throw up
    """

    sky: str
    sky_brightness: float
    sensitivity: float
    rate: float
    visibility: float
    exposure_time: float
    lamps: bool
    our_headlights: float
    street_lamps: float
    windows: float
    wind: tuple[float, float]
    spray: float

    @property
    def wet(self) -> bool:
        """Whether it rains, and so road, ground and clothes are wet."""
        return self.rate > 0

    @property
    def dim(self) -> bool:
        """Whether it is dark enough for lamps to glare."""
        return self.sensitivity > 4

    @property
    def night(self) -> bool:
        """Whether it is night."""
        return self.sensitivity > LINEAR_ABOVE


CLEAR = RainCondition(
    sky="overcast_day",
    sky_brightness=3000.0,
    sensitivity=1.0,
    rate=0.0,
    visibility=20000.0,
    exposure_time=1 / 250,
    lamps=False,
    our_headlights=0.0,
    street_lamps=0.0,
    windows=0.10,
    wind=(1.0, 0.5),
    spray=0.0,
)

RAIN_CONDITIONS = {
    # the same overcast day and road as in the rain, but dry
    "clear": CLEAR,
    "rain_day": replace(
        CLEAR,
        sky_brightness=2200.0,
        rate=25.0,
        visibility=1500.0,
        lamps=True,
        our_headlights=1.0,
        windows=0.5,
        wind=(3.5, 1.5),
        spray=1.0,
    ),
    "rain_dusk": RainCondition(
        sky="overcast_dusk",
        sky_brightness=60.0,
        sensitivity=25.0,
        rate=40.0,
        visibility=1200.0,
        exposure_time=1 / 100,
        lamps=True,
        our_headlights=1.0,
        street_lamps=1.0,
        windows=1.0,
        wind=(5.0, 2.0),
        spray=0.8,
    ),
    "rain_night": RainCondition(
        sky="night",
        sky_brightness=0.30,
        sensitivity=400.0,
        rate=25.0,
        visibility=1200.0,
        exposure_time=1 / 60,
        lamps=True,
        our_headlights=1.0,
        street_lamps=1.0,
        windows=1.0,
        wind=(3.0, 1.0),
        spray=1.0,
    ),
}


def rain_condition(name: str, road: str) -> RainCondition:
    """Get a condition on one of the two roads, "forest" or "city"."""
    condition = RAIN_CONDITIONS[name]
    if condition.sky == "night":
        condition = replace(condition, sky="night_urban" if road == "city" else "night_rural")
        if road == "city":
            condition = replace(condition, sky_brightness=0.25)
    if road == "forest" and condition.sensitivity <= 1.0:
        condition = replace(condition, sensitivity=2.0)  # between the trees there is less sky, the camera opens up
    return condition
