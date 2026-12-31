# Adding a scene or a smoke level

A scene is one entry in the `SCENES` table of a road, plus one line in `smokedrive/data/scenes.csv`. All files of the tables
are in `smokedrive/scenes/`.

| Road | Table | Conditions |
|---|---|---|
| `mountain` | `mountain.py` | smoke |
| `highway` | `highway.py` | smoke |
| `city` | `city.py` | smoke |
| `country` | `country.py` | smoke |
| `forest` | `forest.py` | rain |
| `city_rain` | `city_rain.py` | rain |
| `alpine` | `alpine.py` | snow |
| `prairie` | `prairie.py` | snow |
| `desert` | `desert.py` | dust, glare, night |
| `valley` | `valley.py` | fog, night |

## Add a scene

1. Choose a road.
2. Copy a similar entry in the `SCENES` table of that road.
3. Give the copy a new name that starts with the new number, for example `107_stalled_truck`.
4. Change the columns. The class whose name ends in `Script` explains each column. For a weather scene, see
   [Weather scenes](#weather-scenes).
5. Add a line to `smokedrive/data/scenes.csv`: `number,name,road,no`. Use a number that no other scene has. The last column
   says whether the scene is in the paper.
6. Add the number to the table of scenes in `README.md`.
7. Run the tests: `python -m pytest`.
8. Drive the scene: `python run.py --scene 107 --condition all --driver oracle`.
9. Drive it again with `--driver lane_follow`.
10. Score the runs: `python score.py runs`.
11. Look at the images in the run folders.

## Distances and times

The centre of the road is offset 0. A positive sideways offset is to the left. Traffic keeps to the right, so our lane
has a negative offset. One `country` scene has a one-lane road, where our lane is at offset 0.

| Road | Distances are measured from | Sideways offsets are in | Time 0 is |
|---|---|---|---|
| `mountain` | `start` of the scene | lane widths in `Track` and `parked`, else metres | when our car reaches `start` |
| `highway` | where our car starts | metres | the start of the run |
| `city` | `turn_at` for `hazard`, else x and y in the city | metres | the start of the run |
| `country` | where our car starts | metres | the start of the run |
| `forest`, `city_rain`, `desert`, `valley` | `start` of the scene | metres | when our car reaches `start` |
| `alpine`, `prairie` | `start` of the scene | lane widths | when our car reaches `start` |

`Track` (in `actors.py`) takes keyframes of time, distance and sideways offset. `parked` makes a car that does not move. To
turn a car towards us, set `facing=FACING_US`. Give each road user its own role name. Use car names from
`smokedrive/data/vehicles.json`, or `PERSON`.

## Mountain scenes

Use `tracks` for the other road users. Use `custom_actors` only for what keyframes cannot describe.

## Highway scenes

1. Set `number` to the number that you give the scene in `scenes.csv`.
2. Set `visibility` to 50 or 105 m. For another value, add it to `HIGHWAY_OWN_SMOKE` in `smokedrive/smoke/levels.py`.
3. Do not copy `longest`, `white_sun`, `bright_ground` and `extra_light`. They give some scenes their own look.
4. Choose the `event`. Give the car names that it needs in `cars`, separated by spaces.

| `event` (in `traffic.py`) | Needs in `cars` (number of names) |
|---|---|
| `empty_road` | nothing |
| `stalled_car` | `stalled`, `left` (4), `on` (5) |
| `stalled_car_free_left_lane` | `stalled`, `left` (1), `on` (3) |
| `stalled_car_three_lanes` | `stalled`, `l` (3), `r` (3), `on` (4). Only in the `valley` landscape |
| `lead_car_brakes` | `lead`, `left` (3), `on` (5) |
| `car_cuts_in` | `cutter`, `ahead`, `left` (2), `on` (4) |
| `standing_queue` | `lead`, `jam_e2` (3), `jam_e1` (2), `left` (2), `on` (3) |
| `slowing_convoy` | `lead`, `ahead_a`, `ahead_b`, `left` (3), `on` (4) |
| `slow_car` | `slow`, `left` (2), `on` (3) |
| `police_on_shoulder` | `stalled`, `patrol`, `left` (2), `on` (3) |
| `few_cars_on_slow_road` | `lead`, `left` (1), `on` (3) |
| `few_cars` | `lead`, `left` (1), `on` (3). Also set `slow_zone` and `slow_speed` |
| `dense_traffic` | nothing. Only in the `valley` landscape |
| `evacuation` | nothing |

## City scenes

1. Copy `route` and `turn_at` together from a scene that takes the way you want.
2. Write a `traffic` function that returns the moving cars. Each is a `Drive` along points in x and y.

## Country scenes

Give the new number twice: in `number` and in `CountryRoad(number=...)`.

## Weather scenes

A scene has a `title`, a `start` along the road, a `hazard` and its `actors`.

| Road | `actors` is |
|---|---|
| `forest`, `city_rain` | a function of a `Moment` (in `rain.py`). Place cars with `now.put`. `now.t` is the time |
| `alpine`, `prairie` | a tuple of `Track` and `parked` |
| `desert`, `valley` | a function of the scene and the time `tau`. Place cars with `scene.put` |

The tests check these limits:

- Nobody moves faster than 40 m/s.
- The other road users are in the same places in every condition.
- At the start, our car touches nothing.
- Someone who stands still at the end stands less than `hazard` + 38 m past `start`.
- Our car can reach the finish within 30 s. So `(approach + hazard + 50) / speed` is less than 30. `approach` is the
  distance that our car drives before `start`. The file of the road gives `APPROACH` and the speed. For the snowy roads,
  `APPROACH` is in `snow.py`.

## Add a smoke level

1. Add its name to `LEVEL_NAMES` in `smokedrive/smoke/levels.py`.
2. Add its settings to `LEVELS` and to `HIGHWAY_LEVELS` in the same file.
3. For the city, you can set its exposure in `CITY_GAIN` in `smokedrive/smoke/scene_smoke.py`.
4. You can set the colour of the daylight in `REDDENING` in `smokedrive/sim/worlds/city.py`.
5. Check the visibility. `V_meas` in `sim_log.jsonl` is the visibility along the lane.

New weather conditions are in `smokedrive/weather/conditions.py`.
