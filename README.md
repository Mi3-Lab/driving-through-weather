# Driving Through Weather

This repository is the supporting code to run driving models in closed loop in adverse weather: wildfire smoke, rain,
snow, dust, fog and night. The model sees the camera images and drives the car, and the next images show the result.
The simulator is NVIDIA Isaac Sim.

![Twelve scenes with smoke, dust, rain, snow, fog and night](docs/weather_and_roads.jpg)

Papers that this code supported:

- **Driving Through Wildfire Smoke: Closed-Loop Benchmarking and Failure Diagnosis of Vision-Language-Action Models for
  Autonomous Driving** (arXiv link coming soon). It uses 18 of the smoke scenes.

## What you get

- **106 scenes to drive**: 80 with smoke, and 26 with rain, snow, dust, fog, low sun or night.
- **Hazards**: stalled cars, traffic jams, wrong-way cars, people on the road, fire engines and sharp curves.
- **Clear air for comparison**: each scene also runs in clear air, with the same road, traffic and start.
- **Eight driving models**: [Alpamayo 1.5](https://github.com/NVlabs/alpamayo1.5),
  [Alpamayo 2 Edge](https://github.com/NVlabs/alpamayo2-edge), [AutoVLA](https://github.com/ucla-mobility/AutoVLA),
  [ORION](https://github.com/xiaomi-mlab/Orion), [Qwen-Drive](https://huggingface.co/Qwen/Qwen-Drive-1.0-4B),
  [ReCogDrive](https://github.com/xiaomi-research/recogdrive), [SimLingo](https://github.com/RenzKa/simlingo) and
  [openpilot](https://github.com/commaai/openpilot). You can also [add your own](docs/ADD_A_MODEL.md).
- **Scores** for collisions, route progress and lane drift. Stop signs and right of way are not scored.
- **[A dataset](https://huggingface.co/datasets/Mi3-Lab/driving-through-weather)** with videos of all 106 scenes from four cameras.

## Drive a scene

You need Linux and an NVIDIA RTX GPU.

1. Follow [docs/SETUP.md](docs/SETUP.md).
2. Drive a scene in clear air and in smoke:

   ```bash
   source env.sh
   python run.py --scene 02 --condition clear smoke --driver simlingo
   ```

3. Compute the scores:

   ```bash
   python score.py runs
   ```

`score.py` prints one line per run. This is the result of `prudent`, a simple scripted driver:

```
driver               scene                    condition    seed  progress  in lane  drift m  collision  driving score
prudent              002_straight_stalled_car clear           0      91.2     1.00     0.01         no           91.2
prudent              002_straight_stalled_car smoke           0      91.2     1.00     0.01         no           91.2
```

`prudent` drives if you do not give a `--driver`. It needs no model. To see all scenes, conditions and drivers, use
`python run.py --list`.

To drive many scenes:

```bash
python run.py --scene all --condition clear smoke --driver simlingo        # the 80 smoke scenes
python run.py --scene weather --condition all --driver simlingo            # the 26 weather scenes
```

To drive the 18 scenes of the wildfire smoke paper as in the paper, with three seeds:

```bash
python run.py --scene paper --look paper --condition clear smoke --seed 0 1 2 --driver simlingo --out runs_paper
```

`--look paper` shows the scenes as they looked in the paper. It only works for the mountain scenes, in `clear` and `smoke`.
`--seed` changes the smoke pattern, the camera noise and the random numbers of the model.

## Scenes

| Scenes | Road | `--condition` |
|---|---|---|
| 1 to 18, 52 to 57 | mountain highway (US-50) | smoke, see below |
| 19 to 23, 46 to 48 | city | smoke |
| 24 to 45, 58 to 80 | highways | smoke |
| 49 to 51 | country road | smoke |
| 81 to 85 | forest highway | `rain_day` `rain_dusk` `rain_night` |
| 86 to 89 | city street | `rain_day` `rain_dusk` `rain_night` |
| 90 to 93 | mountain pass in winter | `overcast_snowfall` `whiteout_blowing` `ice_lowsun` |
| 94 to 97 | prairie highway in winter | `overcast_snowfall` `whiteout_blowing` `ice_lowsun` |
| 98 to 101 | desert interstate | `dust` `glare` `night` |
| 102 to 106 | farm road | `fog` `night` `night_fog` |

Every scene also has `clear`. To add a scene, see [docs/ADD_A_SCENE.md](docs/ADD_A_SCENE.md).

Snow and ice are slippery, also with `clear`. A car that brakes or steers too hard slides. This applies to the models, not to the
scripted drivers.

## Smoke

![The same place in clear air and in smoke](docs/clear_and_smoke.jpg)

![Clear air, then 600, 300, 150, 90, 50, 25 and 12 m visibility](docs/smoke_levels.jpg)

| `--condition` | |
|---|---|
| `smoke` | the smoke designed for each scene. In its thickest part you can see about 15 to 140 m, depending on the scene |
| `600m` `300m` `150m` `90m` `25m` `12m` | smoke with this visibility in its thickest part |
| `150m_ground` | a low layer near the ground |
| `50m_wall` | a smoke bank with a sharp front |
| `50m_pockets` | patchy smoke |

In many scenes the car starts in thinner smoke or clear air. It reaches the thickest part after up to about 13 seconds. In the city
scenes the other cars turn their lights on in smoke.

The smoke and the weather look plausible, but we did not validate them against real measurements.

## Citation

Coming soon, together with the arXiv link.
