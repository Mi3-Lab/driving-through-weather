"""The two-lane country road: straight and flat, or a wide bend over a low crest."""

import math

import numpy as np

from smokedrive.scenes.road import Road

LANE_WIDTH = 3.6
SHOULDER_EDGE = 4.8  # where the gravel ends and the land begins
CREST_HEIGHT, CREST_LENGTH = 4.0, 240.0
ROAD_START = -400.0
RAIL_START, RAIL_END = -80.0, 400.0  # guardrails and posts stand along this part
RAIL_GAP = 15.0  # without a guardrail, before and after the bridge


class CountryRoad(Road):
    """The road of one scene. Distances begin where our car starts.

    number       number of the scene, which shapes the hills
    end          where the asphalt ends
    lane_centre  where our car should drive, from the middle of the road
    bend         None, or the radius of a bend to the left
    bridge       None, or where a narrow bridge begins and ends
    """

    guardrail_offset = 6.4
    # With a bend, the land goes all the way round the circle. It closes at this angle, where the hills are level.
    SEAM = 4.04

    def __init__(
        self,
        number: int,
        end: float,
        lane_centre: float,
        bend: float | None = None,
        bridge: tuple[float, float] | None = None,
    ):
        """Lay out the road."""
        self.number, self.end, self.bend, self.bridge = number, end, bend, bridge
        first, last = (bend * (self.SEAM - 2 * math.pi), bend * self.SEAM) if bend else (ROAD_START, end)
        s = np.linspace(first, last, round((last - first) / 0.5) + 1)
        heading, xy, z = np.zeros_like(s), np.stack([s, np.zeros_like(s)], 1), np.zeros_like(s)
        if bend:
            heading = s / bend
            xy = bend * np.stack([np.sin(heading), 1.0 - np.cos(heading)], 1)
            z = self.level_at_seam(s) * CREST_HEIGHT * np.sin(math.pi * s / CREST_LENGTH)
        super().__init__(s, xy, z, heading, LANE_WIDTH, lane_centre)
        # The height map that the low-lying smoke follows only knows the road.
        x, _, z, _ = self.centre_line(np.arange(-60.0, 401.0, 5.0))
        self.grid_x, self.grid_y = np.linspace(x[0], x[-1], 200), np.array([-1000.0, 1000.0])
        self.terrain = np.tile(np.interp(self.grid_x, x, z), (2, 1))

    def level_at_seam(self, s: np.ndarray) -> np.ndarray:
        """Get a factor that is 1, but falls to 0 where the circle closes."""
        if not self.bend:
            return np.ones_like(np.asarray(s, float))
        away = np.abs((np.asarray(s, float) / self.bend - self.SEAM + math.pi) % (2 * math.pi) - math.pi)
        return np.clip(away / 0.5, 0.0, 1.0)

    def ground_height(self, s: np.ndarray, lateral: float | np.ndarray) -> np.ndarray:
        """Get the height of the land: low hills on both sides and higher ones further away."""
        s, lateral = np.asarray(s, float), np.asarray(lateral, float)
        away, along = np.abs(lateral), self.level_at_seam(s)
        phase = 0.73 * self.number + np.where(lateral > 0, 1.4, 0.0)
        rise = np.clip((away - SHOULDER_EDGE) / 30.0, 0.0, 1.0)
        waves = 3.0 * np.sin(0.014 * s + phase) + 2.0 * np.sin(0.031 * s - phase) + 0.3 * np.sin(0.06 * s)
        height = rise * (5.0 + along * waves)
        if self.bridge:  # a dip for the stream
            height = height - 5.0 * rise * np.maximum(0.0, 1.0 - np.abs(s - np.mean(self.bridge)) / 34.0)
        far = np.clip((away - 150.0) / 350.0, 0.0, 1.0)
        hills = 22.0 + along * 16.0 * np.sin(0.0041 * s + phase) + 11.0 * np.sin(0.0063 * away + 1.7 * phase)
        hills = hills + along * 6.0 * np.sin(0.011 * s - 0.009 * away)
        return self.centre_line(s)[2] + height + far * far * (3 - 2 * far) * hills
