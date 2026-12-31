"""The smoke of one run on the mountain road or in the city: its field, how it is drawn, and the daylight it leaves.

Two looks exist. "paper" is the one all closed-loop results in the paper were made with; keep it when you compare with
them. "dataset" is the one of the published videos: there the front of a smoke bank billows and only real lamps glow.
At the fixed levels, light and sky change where the car enters the bank instead of from the first frame.
"""

from dataclasses import replace

from smokedrive.config import MAX_DIMMING
from smokedrive.scenes.base import SceneSmoke
from smokedrive.scenes.city import CityScene
from smokedrive.scenes.mountain import MountainScene
from smokedrive.scenes.timing import BUILD_UP_END, BUILD_UP_START, smoothstep
from smokedrive.smoke.base import Smoke
from smokedrive.smoke.field import LevelField, SmokeField
from smokedrive.smoke.levels import LEVELS, SmokeLevel, wide_sun
from smokedrive.smoke.look import SmokeLook

# Thick smoke hides the sky before it has reached its final density: the sky is covered at a build-up of 1 / lead.
SKY_LEAD = 3.0
SKY_LEAD_BY_LEVEL = {"90m": 4.0, "50m_pockets": 6.0, "25m": 8.0, "12m": 12.0}

# Selects another random pattern of pockets. With the usual one the car passes between them and nearly always sees far.
POCKET_PATTERN = {"005_downhill_evacuation_traffic": 12500}

# Before the car reaches a smoke bank, this share of the dimmed light and covered sky is already there.
SHARE_OUTSIDE_BANK = 0.25


class PaperSmoke(Smoke):
    """The scenes' own smoke as used for the results in the paper."""

    def __init__(self, scene: MountainScene, seed: int = 0, device: str = "cuda"):
        """Set up the scene's own smoke."""
        self.scene = scene
        smoke = scene.script.smoke
        self.field = SmokeField(
            scene.even_visibility, bank=scene.smoke_bank(), seed=seed, device=device, **_texture(smoke.style)
        )
        self.look = SmokeLook(self.field, sky_share=self.sky_share, device=device)

    def sky_share(self, t: float) -> float:
        """Get how much of the sky the smoke hides."""
        return min(1.0, SKY_LEAD * self.scene.smoke_overhead(t))

    def update(self, t: float, car: dict) -> float:
        """Move the smoke to a new moment and get the share of sunlight that reaches the car."""
        place = car["x"], car["y"]
        self.field.build(t, place, car["z"])
        return self.field.vertical_transmission(place, car["z"], t) * (1.0 - MAX_DIMMING * self.scene.smoke_overhead(t))

    def sun_spread(self, t: float, car: dict) -> float:
        """Get how much the smoke widens the sun, which is always fully in this look."""
        return 1.0


class DatasetSmoke(Smoke):
    """A scene's own smoke or one of the nine fixed levels, as in the published videos."""

    def __init__(self, scene: MountainScene | CityScene, condition: str, seed: int = 0, device: str = "cuda"):
        """Set up the smoke for one condition."""
        self.scene = scene
        self.level = LEVELS.get(condition) or SmokeLevel(None, smoke_aloft=1.0, sky_share=1.0)
        self.smoke = smoke = _smoke_at_level(scene.script.smoke, self.level)
        self.bank = scene.smoke_bank(smoke, **({"edge": self.level.front} if self.level.front else {}))
        self.dark_from_start = condition not in LEVELS  # a scene's own bank dims the light before the car enters it
        self.gradual = smoke.style == "gradual"
        self.sky_lead = SKY_LEAD_BY_LEVEL.get(condition, SKY_LEAD)
        self.inside, self.share_reached = 1.0, 1.0  # how far the car is inside a smoke bank, and what it then sees
        self.field = LevelField(
            lambda t: scene.even_visibility(t, smoke),
            bank=self.bank,
            pockets=self.level.pockets and (*self.level.pockets, POCKET_PATTERN.get(scene.name, 0)),
            layer_top=self.level.layer_top,
            terrain=scene.road,
            seed=seed,
            device=device,
            **_texture(smoke.style),
        )
        self.look = SmokeLook(
            self.field, sky_share=self.sky_share, lamp_mask=(0.80, 0.15), use_blocks=True, device=device
        )

    def sky_share(self, t: float) -> float:
        """Get how much of the sky the smoke hides."""
        overhead = self.scene.smoke_overhead(t, self.smoke)
        return self.level.sky_share * min(1.0, self.sky_lead * overhead) * self.share_reached

    def update(self, t: float, car: dict) -> float:
        """Move the smoke to a new moment and get the share of sunlight that reaches the car."""
        place = car["x"], car["y"]
        if self.bank:
            self.inside = share_inside(self.bank, *place)
            if not self.dark_from_start:
                self.share_reached = SHARE_OUTSIDE_BANK + (1.0 - SHARE_OUTSIDE_BANK) * self.inside
        self.field.build(t, place, car["z"])
        overhead = self.level.smoke_aloft * self.scene.smoke_overhead(t, self.smoke) * self.share_reached
        return self.field.vertical_transmission(place, car["z"], t) * (1.0 - MAX_DIMMING * overhead)

    def sun_spread(self, t: float, car: dict) -> float:
        """Get how much the smoke widens the sun (0 to 1), which may only show while the smoke hides the sky."""
        if not wide_sun(self.level.sky_share):
            return 0.0
        if self.bank and not self.dark_from_start:
            # Narrow again well before the far end of the bank, where the sky reappears.
            return (
                min(1.0, max(0.0, (share_inside(self.bank, car["x"], car["y"], fade_before_end=85.0) - 0.3) / 0.7)) ** 2
            )
        if self.gradual:
            sky_covered_at = BUILD_UP_START + (BUILD_UP_END - BUILD_UP_START) * _time_when_covered(self.sky_lead)
            return smoothstep((t - self.scene.clock_offset - sky_covered_at) / 1.5)
        return 1.0


def share_inside(bank: dict, x: float, y: float, fade_before_end: float = 35.0) -> float:
    """Tell how far the car is inside a smoke bank, from 0 outside to 1 inside."""
    past_front = (x - bank["p0"][0]) * bank["u0"][0] + (y - bank["p0"][1]) * bank["u0"][1]
    past_end = (x - bank["p1"][0]) * bank["u1"][0] + (y - bank["p1"][1]) * bank["u1"][1]
    return smoothstep((past_front + 15.0) / 50.0) * (1.0 - smoothstep((past_end + fade_before_end) / 50.0))


def _smoke_at_level(smoke: SceneSmoke, level: SmokeLevel) -> SceneSmoke:
    """Change a scene's smoke to one of the fixed levels."""
    if level.visibility is None:
        return smoke
    if level.front:
        return replace(smoke, style="bank", visibility=float(level.visibility))
    return replace(smoke, visibility=float(level.visibility))


def _texture(style: str) -> dict:
    """Get the texture settings, which are rougher and faster for patchy smoke."""
    if style == "patchy":
        return {"wind": (7.0, 2.0), "coarse_noise": 1.25}
    return {"wind": (3.0, 1.0), "coarse_noise": 0.6}


def _time_when_covered(lead: float, step: float = 0.002) -> float:
    """Find out when the smoke covers the whole sky."""
    fraction = 0.0
    while smoothstep(fraction) * lead < 1.0:
        fraction += step
    return fraction
