"""The conditions of the weather scenes, by kind of road. Every scene can also be driven in "clear" weather."""

RAIN = ("rain_day", "rain_dusk", "rain_night")
SNOW = ("overcast_snowfall", "whiteout_blowing", "ice_lowsun")

WEATHER = {
    "forest": RAIN,
    "city_rain": RAIN,
    "alpine": SNOW,
    "prairie": SNOW,
    "desert": ("dust", "glare", "night"),
    "valley": ("fog", "night", "night_fog"),
}
