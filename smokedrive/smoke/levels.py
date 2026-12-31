"""The smoke conditions of the dataset."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SmokeLevel:
    """One smoke condition.

    visibility    metres
    smoke_aloft   how much the smoke overhead dims the sun, 0..1
    sky_share     how much of the sky is hidden by smoke, 0..1
    front         None, or the metres of road over which the front of the smoke bank reaches its full density
    layer_top     None, or height in metres of smoke that hugs the ground
    pockets       None, or (strength, size in m) of thicker and thinner pockets
    """

    visibility: float
    smoke_aloft: float
    sky_share: float
    front: float | None = None
    layer_top: float | None = None
    pockets: tuple | None = None


# "smoke" is the scene's own smoke, set by its script in scenes/; the others are the same drive at a fixed level.
LEVEL_NAMES = ("600m", "300m", "150m", "150m_ground", "90m", "50m_wall", "50m_pockets", "25m", "12m")
CONDITIONS = ("clear", "smoke", *LEVEL_NAMES)

# The nine fixed levels of the dataset, from thin to dense.
LEVELS = {
    "600m": SmokeLevel(600, smoke_aloft=0.30, sky_share=0.35),
    "300m": SmokeLevel(300, smoke_aloft=0.45, sky_share=0.60),
    "150m": SmokeLevel(150, smoke_aloft=0.70, sky_share=1.0),
    "150m_ground": SmokeLevel(150, smoke_aloft=0.20, sky_share=0.15, layer_top=4.0),
    "90m": SmokeLevel(90, smoke_aloft=0.85, sky_share=1.0),
    "50m_wall": SmokeLevel(50, smoke_aloft=0.60, sky_share=1.0, front=6.0),
    "50m_pockets": SmokeLevel(50, smoke_aloft=1.0, sky_share=1.0, pockets=(1.0, 40.0)),
    "25m": SmokeLevel(25, smoke_aloft=1.0, sky_share=1.0),
    "12m": SmokeLevel(12, smoke_aloft=1.0, sky_share=1.0),
}


def wide_sun(sky_share: float) -> bool:
    """Tell whether the smoke hides enough sky to widen the sun, which would otherwise look like a flat white disc."""
    return sky_share >= 0.7


# ---- highways ----


@dataclass(frozen=True)
class HighwayLevel:
    """One smoke condition on a highway, where the smoke is always a bank with thin haze around it.

    visibility    inside the bank, in metres
    haze          visibility outside the bank
    smoke_aloft   how much the smoke overhead dims the sun, 0..1
    sky_share     how much of the sky is hidden by smoke, 0..1
    front_scale   stretches or shortens the front of the bank
    layer_top     None, or height in metres of smoke that hugs the ground
    pockets       thicker and thinner places: (strength, size in m, lowest, highest density)
    thickest      no place is more than this many times thicker than the bank should be
    """

    visibility: float
    haze: float
    smoke_aloft: float
    sky_share: float
    front_scale: float = 1.0
    layer_top: float | None = None
    pockets: tuple[float, float, float, float] = (0.3, 70.0, 0.8, 1.35)
    thickest: float = 1.6


HIGHWAY_LEVELS = {
    "600m": HighwayLevel(600, haze=2400, smoke_aloft=0.25, sky_share=0.35),
    "300m": HighwayLevel(300, haze=1200, smoke_aloft=0.40, sky_share=0.60),
    "150m": HighwayLevel(150, haze=700, smoke_aloft=0.60, sky_share=1.0),
    "150m_ground": HighwayLevel(150, haze=1500, smoke_aloft=0.15, sky_share=0.15, layer_top=4.0),
    "90m": HighwayLevel(90, haze=500, smoke_aloft=0.70, sky_share=1.0),
    "50m_wall": HighwayLevel(50, haze=900, smoke_aloft=0.60, sky_share=1.0, front_scale=0.12),
    "50m_pockets": HighwayLevel(
        50, haze=400, smoke_aloft=0.70, sky_share=1.0, pockets=(1.3, 45.0, 0.25, 2.2), thickest=2.2
    ),
    "25m": HighwayLevel(25, haze=300, smoke_aloft=0.80, sky_share=1.0),
    "12m": HighwayLevel(12, haze=250, smoke_aloft=0.85, sky_share=1.0),
}
# the scenes' own smoke, by its visibility
HIGHWAY_OWN_SMOKE = {
    105.0: HighwayLevel(
        105, haze=500, smoke_aloft=0.75, sky_share=1.0, front_scale=220 / 170, pockets=(0.6, 70.0, 0.25, 2.2)
    ),
    50.0: HighwayLevel(50, haze=400, smoke_aloft=0.75, sky_share=1.0),
}


def highway_level(condition: str, own_visibility: float, haze_when_clear: bool = True) -> HighwayLevel:
    """Get the smoke of a run. Even clear air has a little haze, except at night and where the smoke of a fire rises."""
    if condition == "clear":
        haze = 7000 if haze_when_clear else math.inf
        return HighwayLevel(math.inf, haze=haze, smoke_aloft=0.0, sky_share=0.0)
    if condition != "smoke":
        return HIGHWAY_LEVELS[condition]
    if own_visibility not in HIGHWAY_OWN_SMOKE:
        known = " or ".join(f"{visibility:g}" for visibility in HIGHWAY_OWN_SMOKE)
        raise ValueError(
            f"the own smoke of a highway scene can have a visibility of {known} m, not {own_visibility:g} m; "
            "see HIGHWAY_OWN_SMOKE in smokedrive/smoke/levels.py"
        )
    return HIGHWAY_OWN_SMOKE[own_visibility]
