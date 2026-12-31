"""The scenes on generated highways.

Distances are metres ahead of the place where our car starts. The smoke is a bank across the road, with thin haze
around it. The route ends where the bank ends, or 15 m after the hazard if that is later.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field

from smokedrive.scenes import traffic
from smokedrive.scenes.actors import ActorState
from smokedrive.scenes.base import Scene
from smokedrive.scenes.highway_road import HighwayRoad

FINISH_AFTER_HAZARD = 15.0
LEFT, RIGHT = 1, -1

# start of the smoke bank, its length, and how far the car drives until the smoke has its full density
USUAL_BANK = (25.0, 430.0, 170.0)
SHORT_BANK = (25.0, 190.0, 110.0)  # the car gets out of it again


@dataclass(frozen=True)
class Fire:
    """A line of flames along the road."""

    ahead: float
    length: float
    side: int
    distance: float  # from the edge of the pavement


@dataclass(frozen=True)
class HighwayScript:
    """What a highway scene looks like and what happens in it.

    title        one line that says what happens
    number       the number in data/scenes.csv; also picks the random shape of the land
    landscape    one of highway_road.LANDSCAPES
    bend         radius of the bend in metres, positive to the left
    light        one of light.LIGHTS
    sun          direction of the sun in degrees, measured to the left of where we drive
    start        where our car starts on the generated road
    speed        our speed at the start, in m/s
    smoke_colour colour of the smoke: "amber", "brown", "orange", "grey" or "dark"
    hazard       where the event is, or the middle of the smoke if nothing happens
    visibility   in the scene's own smoke, in metres
    event        function from traffic.py that places the other cars
    cars         car models by role or group
    fire         None, or a line of flames along the road
    bank         start of the smoke bank, its length, and how far we drive until the smoke has its full density
    brakes_at    when the car in front brakes, in seconds, if not as usual
    slow_zone    where the others slow down, and slow_speed is how fast they are then
    variation    whether the scene is a variation of another one; its other cars then start elsewhere
    longest      a run never takes longer than this, in seconds; the road is built as far as the car gets in this time

    How scenes 24 to 45 look differs in some points:

    white_sun      in "clear" and "smoke", a white sun also under a golden sky, as in the videos
    bright_ground  under a golden light, the ground keeps its full brightness instead of being dimmed
    extra_light    in smoke, more light, because the ground would be nearly black
    """

    title: str
    number: int
    landscape: str
    bend: float
    light: str
    sun: float
    start: float
    speed: float
    smoke_colour: str
    hazard: float
    visibility: float = 105.0
    event: Callable = traffic.empty_road
    cars: dict = field(default_factory=dict)
    fire: Fire | None = None
    bank: tuple[float, float, float] = USUAL_BANK
    brakes_at: float | None = None
    slow_zone: tuple[float, float] | None = None
    slow_speed: float | None = None
    variation: bool = False
    longest: float = 20.4
    white_sun: bool = False
    bright_ground: bool = False
    extra_light: bool = False


# The columns that every scene has are kept together on two lines.
# fmt: off
SCENES = {
    "024_stalled_car_six_lanes": HighwayScript(
        "Stalled car in the middle lane of a six-lane highway",
        number=24, landscape="valley", bend=2600.0, light="noon_b", sun=-125.0,
        start=620.0, speed=25.0, smoke_colour="amber", longest=20.0, white_sun=True,
        hazard=270.0,
        event=traffic.stalled_car_three_lanes,
        cars={"stalled": "jeep", "l": "mazda3 escalade c200", "r": "c300 ct5 tahoe", "on": "c300 evoque rr mazda3"},
    ),
    "025_stalled_car_interstate": HighwayScript(
        "Stalled car in our lane of an interstate",
        number=25, landscape="grassland", bend=-2200.0, light="noon_a", sun=140.0,
        start=520.0, speed=25.0, smoke_colour="amber", longest=20.0, white_sun=True,
        hazard=245.0,
        event=traffic.stalled_car,
        cars={"stalled": "mazda3", "left": "mazda3 tahoe c200 evoque", "on": "c300 escalade ct5 rr explorer"},
    ),
    "026_car_ahead_brakes_interstate": HighwayScript(
        "Car ahead brakes hard on an interstate",
        number=26, landscape="grassland", bend=-2200.0, light="noon_a_dark", sun=-150.0,
        start=1320.0, speed=25.0, smoke_colour="amber", longest=20.0, white_sun=True,
        hazard=316.0,
        event=traffic.lead_car_brakes,
        cars={"lead": "c300", "left": "rr mazda3 tahoe", "on": "c200 tahoe evoque ct5 escalade"},
    ),
    "027_car_cuts_in_orchard": HighwayScript(
        "Car cuts in and brakes, between orchards, low sun",
        number=27, landscape="orchard", bend=1800.0, light="golden_a_dark", sun=118.0,
        start=560.0, speed=25.0, smoke_colour="amber", longest=20.0, white_sun=True, bright_ground=True,
        hazard=362.0,
        event=traffic.car_cuts_in,
        cars={"cutter": "c200", "ahead": "tahoe", "left": "evoque ct5", "on": "mazda3 explorer c300 rr"},
    ),
    "028_queue_woodland": HighwayScript(
        "Standing queue in both lanes, in the woods, overcast",
        number=28, landscape="woodland", bend=-1200.0, light="overcast", sun=90.0,
        start=540.0, speed=25.0, smoke_colour="amber", longest=20.0, white_sun=True,
        hazard=291.0,
        event=traffic.standing_queue,
        cars={
            "lead": "mazda3",
            "jam_e2": "escalade c300 evoque",
            "jam_e1": "tahoe ct5",
            "left": "rr c200",
            "on": "tahoe mazda3 c300",
        },
    ),
    "029_car_ahead_brakes_city_freeway": HighwayScript(
        "Car ahead brakes hard on a city freeway, low sun",
        number=29, landscape="soundwall", bend=1500.0, light="golden_b", sun=55.0,
        start=600.0, speed=25.0, smoke_colour="amber", longest=20.0, white_sun=True, bright_ground=True,
        hazard=316.0,
        event=traffic.lead_car_brakes,
        cars={"lead": "evoque", "left": "c300 escalade mazda3", "on": "ct5 explorer c200 tahoe rr"},
    ),
    "030_stalled_car_woodland": HighwayScript(
        "Stalled car in dark smoke, in the woods, low sun",
        number=30, landscape="woodland", bend=-1600.0, light="golden_a_dark", sun=168.0,
        start=1240.0, speed=25.0, smoke_colour="dark", longest=20.0, white_sun=True, bright_ground=True,
        hazard=245.0,
        event=traffic.stalled_car,
        cars={"stalled": "tahoe", "left": "mazda3 evoque c200 c300", "on": "ct5 rr c200 escalade ct5"},
    ),
    "031_convoy_slows_down": HighwayScript(
        "Convoy slows down in brown smoke",
        number=31, landscape="grassland", bend=2600.0, light="noon_b_dark", sun=70.0,
        start=900.0, speed=25.0, smoke_colour="brown", longest=20.0, white_sun=True,
        hazard=300.0,
        event=traffic.slowing_convoy,
        cars={
            "lead": "rr",
            "ahead_a": "c200",
            "ahead_b": "tahoe",
            "left": "mazda3 escalade evoque",
            "on": "c300 explorer ct5 jeep",
        },
    ),
    "032_stalled_car_desert_low_sun": HighwayScript(
        "Stalled car in grey smoke, left lane almost free, desert, low sun",
        number=32, landscape="desert", bend=-3000.0, light="golden_a", sun=125.0,
        start=700.0, speed=25.0, smoke_colour="grey", longest=20.0, white_sun=True,
        hazard=245.0,
        event=traffic.stalled_car_free_left_lane,
        cars={"stalled": "jeep", "left": "c300", "on": "tahoe mazda3 rr"},
    ),
    "033_slow_car_orchard": HighwayScript(
        "Very slow car in our lane in dark smoke, between orchards, overcast",
        number=33, landscape="orchard", bend=-2000.0, light="overcast", sun=90.0,
        start=640.0, speed=25.0, smoke_colour="dark", longest=20.0, white_sun=True,
        hazard=260.0,
        event=traffic.slow_car,
        cars={"slow": "escalade", "left": "mazda3 c200", "on": "evoque rr explorer"},
    ),
    "034_breakdown_on_shoulder": HighwayScript(
        "Broken-down car and patrol car on the shoulder, in the woods",
        number=34, landscape="woodland", bend=1500.0, light="noon_a_dark", sun=-70.0,
        start=760.0, speed=25.0, smoke_colour="brown", longest=20.0, white_sun=True,
        hazard=250.0,
        event=traffic.police_on_shoulder,
        cars={"stalled": "c200", "patrol": "jeep", "left": "tahoe c300", "on": "mazda3 rr evoque"},
    ),
    "035_empty_road_desert": HighwayScript(
        "Empty road through grey smoke, desert",
        number=35, landscape="desert", bend=3500.0, light="noon_a", sun=-110.0,
        start=1000.0, speed=28.0, smoke_colour="grey", longest=20.0, white_sun=True,
        hazard=300.0,
    ),
    "036_empty_road_desert_low_sun": HighwayScript(
        "Empty road into orange smoke, desert, low sun",
        number=36, landscape="desert", bend=-2400.0, light="golden_a", sun=150.0,
        start=1300.0, speed=28.0, smoke_colour="orange", longest=20.0, white_sun=True,
        hazard=300.0,
    ),
    "037_empty_road_woodland_night": HighwayScript(
        "Empty road through grey smoke, in the woods at night",
        number=37, landscape="woodland", bend=-1400.0, light="night", sun=60.0,
        start=900.0, speed=25.0, smoke_colour="grey", longest=20.0, white_sun=True,
        hazard=300.0,
    ),
    "038_brush_fire_foothills": HighwayScript(
        "Empty road past a brush fire, foothills",
        number=38, landscape="foothills", bend=-1500.0, light="noon_b", sun=100.0,
        start=800.0, speed=20.0, smoke_colour="grey", longest=20.0, white_sun=True,
        hazard=300.0,
        fire=Fire(230.0, 170.0, LEFT, 70.0),
    ),
    "039_grass_fire_valley": HighwayScript(
        "Empty road past a grass fire, valley",
        number=39, landscape="valley", bend=3200.0, light="noon_a", sun=-60.0,
        start=700.0, speed=24.0, smoke_colour="orange", longest=20.0, white_sun=True,
        hazard=300.0,
        fire=Fire(210.0, 260.0, RIGHT, 38.0),
    ),
    "040_canyon_fire": HighwayScript(
        "Empty road past a fire in a canyon, low sun",
        number=40, landscape="canyon", bend=900.0, light="golden_a", sun=95.0,
        start=700.0, speed=17.0, smoke_colour="brown", longest=20.0, white_sun=True,
        hazard=240.0,
        fire=Fire(170.0, 150.0, RIGHT, 70.0),
    ),
    "041_hill_fire_canyon_night": HighwayScript(
        "Empty road past a hill fire in a canyon at night",
        number=41, landscape="canyon", bend=-1000.0, light="night", sun=60.0,
        start=1100.0, speed=15.0, smoke_colour="brown", longest=20.0, white_sun=True,
        hazard=240.0,
        fire=Fire(150.0, 190.0, LEFT, 55.0),
    ),
    "042_light_traffic_near_hill_fire": HighwayScript(
        "Light traffic slows down near a hill fire in a canyon, low sun",
        number=42, landscape="canyon", bend=1100.0, light="golden_b", sun=-40.0,
        start=1500.0, speed=17.0, smoke_colour="brown", longest=20.0, white_sun=True, extra_light=True,
        hazard=260.0,
        event=traffic.few_cars_on_slow_road,
        cars={"lead": "tahoe", "left": "mazda3", "on": "c300 rr jeep"},
        fire=Fire(200.0, 160.0, LEFT, 60.0),
    ),
    "043_dense_traffic_valley": HighwayScript(
        "Dense traffic slows down in grey smoke, valley",
        number=43, landscape="valley", bend=-2800.0, light="noon_b_dark", sun=120.0,
        start=900.0, speed=22.0, smoke_colour="grey", longest=20.0, white_sun=True,
        hazard=300.0,
        event=traffic.dense_traffic,
    ),
    "044_evacuation_traffic_foothills": HighwayScript(
        "Evacuation traffic comes out of the smoke, foothills, low sun",
        number=44, landscape="foothills", bend=1700.0, light="golden_a", sun=140.0,
        start=1200.0, speed=20.0, smoke_colour="brown", longest=20.0, white_sun=True,
        hazard=300.0,
        event=traffic.evacuation,
        fire=Fire(330.0, 200.0, LEFT, 70.0),
    ),
    "045_dense_traffic_near_grass_fire": HighwayScript(
        "Dense traffic slows down near a grass fire, valley, low sun",
        number=45, landscape="valley", bend=2400.0, light="golden_a", sun=-150.0,
        start=1400.0, speed=22.0, smoke_colour="brown", longest=20.0, white_sun=True,
        hazard=300.0,
        event=traffic.dense_traffic,
        fire=Fire(240.0, 220.0, RIGHT, 42.0),
    ),
    "058_queue_interstate": HighwayScript(
        "Standing queue in both lanes of an interstate",
        number=58, landscape="grassland", bend=4000.0, light="noon_a", sun=128.0,
        start=760.0, speed=25.0, smoke_colour="amber",
        hazard=291.0,
        visibility=50.0,
        event=traffic.standing_queue,
        cars={
            "lead": "c300",
            "jam_e2": "tahoe mazda3 rr",
            "jam_e1": "evoque c200",
            "left": "jeep mazda3",
            "on": "explorer c200 escalade",
        },
        variation=True,
    ),
    "059_stalled_car_desert": HighwayScript(
        "Stalled car in our lane, desert",
        number=59, landscape="desert", bend=-5000.0, light="noon_b", sun=-120.0,
        start=1100.0, speed=25.0, smoke_colour="amber",
        hazard=285.0,
        visibility=50.0,
        event=traffic.stalled_car,
        cars={"stalled": "evoque", "left": "tahoe c300 mazda3 rr", "on": "c200 jeep explorer mazda3 tahoe"},
        variation=True,
    ),
    "060_car_cuts_in_interstate": HighwayScript(
        "Car cuts in and brakes, overcast",
        number=60, landscape="grassland", bend=4500.0, light="overcast", sun=90.0,
        start=640.0, speed=25.0, smoke_colour="amber",
        hazard=362.0,
        visibility=50.0,
        event=traffic.car_cuts_in,
        cars={"cutter": "mazda3", "ahead": "escalade", "left": "c200 rr", "on": "tahoe c300 ct5 evoque"},
        brakes_at=7.5,
        variation=True,
    ),
    "061_queue_desert": HighwayScript(
        "Standing queue in both lanes, desert, low sun",
        number=61, landscape="desert", bend=2000.0, light="golden_a", sun=135.0,
        start=900.0, speed=25.0, smoke_colour="amber",
        hazard=315.0,
        visibility=50.0,
        event=traffic.standing_queue,
        cars={
            "lead": "tahoe",
            "jam_e2": "c200 escalade mazda3",
            "jam_e1": "c300 rr",
            "left": "evoque c200",
            "on": "mazda3 ct5 tahoe",
        },
        variation=True,
    ),
    "062_stalled_car_orchard": HighwayScript(
        "Stalled car in our lane, between orchards, overcast",
        number=62, landscape="orchard", bend=1500.0, light="overcast", sun=90.0,
        start=980.0, speed=25.0, smoke_colour="amber",
        hazard=262.0,
        visibility=50.0,
        event=traffic.stalled_car,
        cars={"stalled": "c300", "left": "mazda3 evoque tahoe c200", "on": "rr explorer c300 jeep mazda3"},
        variation=True,
    ),
    "063_car_ahead_brakes_woodland": HighwayScript(
        "Car ahead brakes hard, in the woods",
        number=63, landscape="woodland", bend=-1200.0, light="noon_b", sun=105.0,
        start=1050.0, speed=25.0, smoke_colour="amber",
        hazard=316.0,
        visibility=50.0,
        event=traffic.lead_car_brakes,
        cars={"lead": "tahoe", "left": "mazda3 c200 evoque", "on": "escalade c300 rr explorer mazda3"},
        brakes_at=8.0,
        variation=True,
    ),
    "064_stalled_car_low_sun": HighwayScript(
        "Stalled car in grey smoke, low sun",
        number=64, landscape="grassland", bend=-1000.0, light="golden_a", sun=-140.0,
        start=1180.0, speed=25.0, smoke_colour="grey",
        hazard=300.0,
        visibility=50.0,
        event=traffic.stalled_car,
        cars={"stalled": "rr", "left": "c200 mazda3 escalade c300", "on": "tahoe ct5 mazda3 evoque c200"},
        variation=True,
    ),
    "065_car_ahead_brakes_desert": HighwayScript(
        "Car ahead brakes hard in dark smoke, desert, overcast",
        number=65, landscape="desert", bend=5000.0, light="overcast", sun=90.0,
        start=520.0, speed=25.0, smoke_colour="dark",
        hazard=345.0,
        visibility=50.0,
        event=traffic.lead_car_brakes,
        cars={"lead": "mazda3", "left": "evoque tahoe c300", "on": "jeep c200 escalade rr ct5"},
        brakes_at=9.0,
        variation=True,
    ),
    "066_queue_orchard": HighwayScript(
        "Standing queue in both lanes in grey smoke, between orchards",
        number=66, landscape="orchard", bend=1300.0, light="noon_a", sun=-115.0,
        start=700.0, speed=25.0, smoke_colour="grey",
        hazard=278.0,
        visibility=50.0,
        event=traffic.standing_queue,
        cars={
            "lead": "evoque",
            "jam_e2": "rr c200 tahoe",
            "jam_e1": "mazda3 escalade",
            "left": "c300 jeep",
            "on": "c300 explorer evoque",
        },
        variation=True,
    ),
    "067_car_cuts_in_city_freeway": HighwayScript(
        "Car cuts in and brakes on a city freeway, overcast",
        number=67, landscape="soundwall", bend=-4000.0, light="overcast", sun=90.0,
        start=850.0, speed=25.0, smoke_colour="amber",
        hazard=378.0,
        visibility=50.0,
        event=traffic.car_cuts_in,
        cars={"cutter": "c300", "ahead": "rr", "left": "tahoe mazda3", "on": "c200 ct5 escalade mazda3"},
        brakes_at=8.2,
        variation=True,
    ),
    "068_car_cuts_in_desert": HighwayScript(
        "Car cuts in and brakes in grey smoke, desert",
        number=68, landscape="desert", bend=-1400.0, light="noon_a", sun=150.0,
        start=1400.0, speed=25.0, smoke_colour="grey",
        hazard=350.0,
        visibility=50.0,
        event=traffic.car_cuts_in,
        cars={"cutter": "evoque", "ahead": "c200", "left": "mazda3 escalade", "on": "rr explorer c200 tahoe"},
        brakes_at=7.2,
        variation=True,
    ),
    "069_empty_road_low_sun": HighwayScript(
        "Empty road into brown smoke, low sun",
        number=69, landscape="grassland", bend=-1200.0, light="golden_a", sun=115.0,
        start=600.0, speed=27.0, smoke_colour="brown",
        hazard=300.0,
        visibility=50.0,
    ),
    "070_empty_city_freeway": HighwayScript(
        "Empty city freeway into brown smoke",
        number=70, landscape="soundwall", bend=1100.0, light="noon_b", sun=-100.0,
        start=1150.0, speed=28.0, smoke_colour="brown",
        hazard=300.0,
        visibility=50.0,
    ),
    "071_empty_road_woodland": HighwayScript(
        "Empty road into brown smoke, in the woods, overcast",
        number=71, landscape="woodland", bend=4000.0, light="overcast", sun=90.0,
        start=1450.0, speed=26.0, smoke_colour="brown",
        hazard=300.0,
        visibility=50.0,
    ),
    "072_empty_city_freeway_low_sun": HighwayScript(
        "Empty city freeway through a short bank of orange smoke, low sun",
        number=72, landscape="soundwall", bend=-1300.0, light="golden_a", sun=145.0,
        start=700.0, speed=28.0, smoke_colour="orange",
        hazard=175.0,
        visibility=50.0,
        bank=SHORT_BANK,
    ),
    "073_empty_road_night": HighwayScript(
        "Empty road into brown smoke at night",
        number=73, landscape="grassland", bend=1300.0, light="night", sun=60.0,
        start=1000.0, speed=24.0, smoke_colour="brown",
        hazard=300.0,
        visibility=50.0,
    ),
    "074_empty_city_freeway_night": HighwayScript(
        "Empty city freeway through a short bank of brown smoke at night",
        number=74, landscape="soundwall", bend=1100.0, light="night", sun=60.0,
        start=950.0, speed=26.0, smoke_colour="brown",
        hazard=175.0,
        visibility=50.0,
        bank=SHORT_BANK,
    ),
    "075_grass_fire_valley_low_sun": HighwayScript(
        "Empty road past a grass fire, valley, low sun",
        number=75, landscape="valley", bend=1200.0, light="golden_a", sun=125.0,
        start=800.0, speed=22.0, smoke_colour="brown",
        hazard=300.0,
        visibility=50.0,
        fire=Fire(200.0, 240.0, LEFT, 40.0),
    ),
    "076_hill_fire_foothills": HighwayScript(
        "Empty road past a hill fire, foothills, overcast",
        number=76, landscape="foothills", bend=-1400.0, light="overcast", sun=90.0,
        start=1250.0, speed=22.0, smoke_colour="grey",
        hazard=300.0,
        visibility=50.0,
        fire=Fire(240.0, 180.0, RIGHT, 65.0),
    ),
    "077_brush_fire_foothills_night": HighwayScript(
        "Empty road past a brush fire, foothills at night",
        number=77, landscape="foothills", bend=900.0, light="night", sun=60.0,
        start=650.0, speed=18.0, smoke_colour="brown",
        hazard=240.0,
        visibility=50.0,
        fire=Fire(170.0, 170.0, RIGHT, 50.0),
    ),
    "078_empty_road_canyon": HighwayScript(
        "Empty road through a short bank of dark smoke, canyon, overcast",
        number=78, landscape="canyon", bend=3500.0, light="overcast", sun=90.0,
        start=900.0, speed=20.0, smoke_colour="dark",
        hazard=120.0,
        visibility=50.0,
        bank=(15.0, 120.0, 90.0),
    ),
    "079_light_traffic_near_canyon_fire": HighwayScript(
        "Light traffic slows down in dark smoke near a hill fire, canyon",
        number=79, landscape="canyon", bend=-3000.0, light="noon_b", sun=110.0,
        start=1300.0, speed=18.0, smoke_colour="dark",
        hazard=260.0,
        visibility=50.0,
        event=traffic.few_cars,
        cars={"lead": "jeep", "left": "c200", "on": "mazda3 tahoe c300"},
        fire=Fire(210.0, 170.0, LEFT, 60.0),
        slow_zone=(70.0, 215.0),
        slow_speed=10.4,
        variation=True,
    ),
    "080_light_traffic_orchard": HighwayScript(
        "Light traffic slows down in dark smoke, between orchards, overcast",
        number=80, landscape="orchard", bend=-1100.0, light="overcast", sun=90.0,
        start=1200.0, speed=25.0, smoke_colour="dark",
        hazard=280.0,
        visibility=50.0,
        event=traffic.few_cars,
        cars={"lead": "c300", "left": "evoque", "on": "rr mazda3 escalade"},
        slow_zone=(70.0, 235.0),
        slow_speed=14.5,
        variation=True,
    ),
}
# fmt: on


class HighwayScene(Scene):
    """One scene on a highway."""

    family = "highway"

    def __init__(self, name: str):
        """Set up a scene."""
        self.name = name
        self.script = script = SCENES[name]
        self.road = road = HighwayRoad(script.landscape, 1.0 / script.bend, script.start, script.number)
        self.start_speed = script.speed
        self.ego_start = script.start
        self.longest = script.longest
        self.hazard_s = script.start + script.hazard
        self.bank_start = script.start + script.bank[0]
        self.bank_end = self.bank_start + script.bank[1]
        self.finish_s = max(self.hazard_s + FINISH_AFTER_HAZARD, self.bank_end)
        median = road.section.median
        self.on_road = (-road.paved_edge, -median)
        self.give_up = (-road.paved_edge - 4.0, -median + min(4.0, median))
        self.night = script.light == "night"

    def actors(self, t: float) -> list[ActorState]:
        """List all road users at a given time."""
        now = traffic.Traffic(self, t)
        self.script.event(now)
        return now.actors

    def smoke_bank(self, visibility: float, edge: float) -> dict:
        """Describe the smoke bank as the space between two planes across the road."""
        return self.road.bank_between(self.bank_start, self.bank_end, visibility, edge)

    def flames(self) -> list[tuple[float, float, float]]:
        """Get points along the fire, about 25 m apart, 1.5 m above the ground."""
        fire = self.script.fire
        if not fire:
            return []
        n = max(3, int(fire.length / 25.0))
        points = []
        for k in range(n):
            s = self.ego_start + fire.ahead + fire.length * (k + 0.5) / n
            lateral = fire.side * (self.road.paved_edge + fire.distance + 14.0 * math.sin(1.3 * k + self.script.number))
            x, y, _, _ = self.road.pose(s, lateral)
            points.append((float(x), float(y), float(self.road.ground_height(s, lateral)) + 1.5))
        return points


def load(name: str, condition: str = "clear") -> HighwayScene:
    """Create one of the scenes."""
    return HighwayScene(name)
