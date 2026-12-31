"""The light on the highways and the country road: sky, sun, and how the camera deals with them."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Light:
    """One kind of light.

    sky                 name of the sky image in the assets
    sky_brightness      brightness of that image
    sun_brightness      brightness of the sun compared with the sky
    sun_height          of the sun above the horizon, in degrees
    sun_in_image        direction of the sun in the sky image, in degrees
    sun_size            how wide the sun is, in degrees
    sun_colour          colour of the sunlight
    sun_visible         whether the sun itself can be seen
    film_iso            sensitivity of the renderer
    exposure            brightness that the camera aims for in the middle of its first images
    glare               share of the image's light that the lens spreads over everything
    saturation          of the camera image
    white_balance       of the camera image
    sky_lift, sky_saturation, sky_warmth
                        how the blue sky is brightened, muted and warmed at the horizon; clouds stay as they are
    airlight            colour of the light that smoke scatters
    airlight_variation  how much lighter and darker parts of the smoke differ
    """

    sky: str
    airlight: tuple[float, float, float]
    exposure: float
    sun_brightness: float
    sun_height: float
    sun_in_image: float
    sky_brightness: float = 330.0
    sun_size: float = 0.53
    sun_colour: tuple[float, float, float] = (1.0, 1.0, 1.0)
    sun_visible: bool = False
    film_iso: float = 100.0
    glare: float = 0.02
    saturation: float = 1.0
    white_balance: tuple[float, float, float] = (1.0, 1.0, 1.0)
    sky_lift: float = 1.0
    sky_saturation: float = 1.0
    sky_warmth: float = 0.0
    airlight_variation: float = 0.15


def _noon(sky: str, **sun: float) -> Light:
    """Sun high in the sky, with a few clouds."""
    return Light(
        sky,
        **sun,
        airlight=(0.235, 0.165, 0.100),
        exposure=0.20,
        sky_brightness=600.0,
        sun_visible=True,
        film_iso=50.0,
        saturation=0.9,
        sky_lift=1.9,
        sky_saturation=0.80,
    )


LIGHTS = {
    "noon_a": _noon("noon_a", sun_brightness=4.645, sun_height=47.88, sun_in_image=145.27),
    "noon_b": _noon("noon_b", sun_brightness=4.274, sun_height=43.01, sun_in_image=147.14),
    "golden_a": Light(  # clear sky, sun 18 degrees high
        "golden_a",
        airlight=(0.200, 0.120, 0.060),
        exposure=0.21,
        sun_brightness=8.089,
        sun_height=18.36,
        sun_in_image=146.86,
        sun_colour=(1.0, 0.87, 0.72),
        sun_visible=True,
        film_iso=200.0,
        saturation=0.88,
        white_balance=(1.07, 1.0, 0.86),
        sky_lift=3.5,
        sky_saturation=0.50,
        sky_warmth=1.0,
    ),
    "golden_b": Light(  # sun hidden, just above the horizon
        "golden_b",
        airlight=(0.110, 0.072, 0.042),
        exposure=0.30,
        sun_brightness=0.0013,
        sun_height=7.88,
        sun_in_image=148.94,
        sun_size=3.0,
    ),
    "overcast": Light(
        "overcast",
        airlight=(0.170, 0.135, 0.100),
        exposure=0.32,
        sun_brightness=0.0,
        sun_height=34.85,
        sun_in_image=99.23,
        sun_size=3.0,
        glare=0.03,
    ),
    "night": Light(  # a moon behind clouds; our own headlights do most of the work
        "overcast",
        airlight=(0.030, 0.029, 0.027),
        exposure=0.035,
        sun_brightness=1.2,
        sun_height=34.85,
        sun_in_image=99.23,
        sun_size=0.8,
        sky_brightness=16.5,
        film_iso=400.0,
        glare=0.01,
        saturation=0.65,
        airlight_variation=0.0,
    ),
}

# Darker variants with a deeper blue sky.
_DARK = {"film_iso": 100.0, "sky_lift": 1.0, "sky_saturation": 1.0, "sky_warmth": 0.0, "white_balance": (1.0, 1.0, 1.0)}
LIGHTS["noon_a_dark"] = replace(LIGHTS["noon_a"], exposure=0.13, **_DARK)
LIGHTS["noon_b_dark"] = replace(LIGHTS["noon_b"], exposure=0.13, **_DARK)
LIGHTS["golden_a_dark"] = replace(
    LIGHTS["golden_a"], exposure=0.15, sun_brightness=3.370, sun_colour=(1.0, 0.866, 0.537), **_DARK
)

# On the country road.
_COUNTRY = {"airlight": (0.22, 0.15, 0.09), "film_iso": 100.0, "sun_visible": False, "airlight_variation": 0.0}
LIGHTS["country_noon"] = replace(LIGHTS["noon_a"], sun_colour=(1.0, 0.96, 0.90), **_COUNTRY)
LIGHTS["country_low_sun"] = replace(
    LIGHTS["golden_a"],
    sun_colour=(1.0, 0.74, 0.45),
    sky_lift=5.5,
    sky_saturation=0.40,
    sky_warmth=0.0,
    **_COUNTRY,
)
