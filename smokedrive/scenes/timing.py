"""Small helpers for things that change over time."""

import math

# Gradually thickening smoke builds up between these times, in seconds after the start of the scene.
BUILD_UP_START, BUILD_UP_END = 1.0, 10.0


def smoothstep(x: float) -> float:
    """Go smoothly from 0 to 1 as x goes from 0 to 1."""
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def build_up(t: float) -> float:
    """Get how much of its final density thickening smoke has reached (0 to 1)."""
    return smoothstep((float(t) - BUILD_UP_START) / (BUILD_UP_END - BUILD_UP_START))


def thickening(final_visibility: float, t: float) -> float:
    """Get the visibility of smoke that is still building up."""
    share = build_up(t)
    return final_visibility / share if share else math.inf
