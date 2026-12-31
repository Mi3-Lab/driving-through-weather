"""What the simulator and the weather must agree on at night: the low beams, and the sensitivity of the images."""

import math

HEADLIGHTS = ((3.72, 0.72, 0.66), (3.72, -0.72, 0.66))  # places on our car
AIMED_DOWN = math.radians(1.6)
LINEAR_IMAGE_SCALE = 0.30  # sensitivity of the linear night images compared with daytime images


def low_beam(yaw, pitch, xp):
    """Get the brightness of a low beam, about 1 at its brightest, in a direction in radians to the left and up.

    `xp` is numpy or torch, whichever the angles belong to. The beam has a bright spot a little to the right and a wide
    flat part, both cut off just below the horizon, some stray light above that, and a shield towards the ground nearby.
    """
    spot = xp.exp(-((yaw + 0.03) ** 2) / (2 * 0.10**2) - ((pitch + AIMED_DOWN) ** 2) / (2 * 0.020**2))
    wide = 0.16 * xp.exp(-(yaw**2) / (2 * 0.42**2) - ((pitch + 0.075) ** 2) / (2 * 0.060**2))
    below_edge = 1.0 / (1.0 + xp.exp((pitch + 0.006) / 0.0045))
    stray = 0.012 * xp.exp(-(yaw**2) / (2 * 0.45**2)) * xp.exp(-xp.clip(pitch, 0.0, None) / 0.22)
    shield = xp.exp(-((xp.clip(-pitch - 0.14, 0.0, None) / 0.09) ** 2))
    return (spot + wide) * below_edge * shield + stray * (1.0 - below_edge)
