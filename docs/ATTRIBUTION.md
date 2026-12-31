# Sources and licences

## Vehicles

From Sketchfab, licence CC BY 4.0, converted to USD. The name in parentheses is the one in `smokedrive/data/vehicles.json`:

- [Range Rover Sport (2018)](https://sketchfab.com/3d-models/d0820434bec045a2b141a4e1f71d192e) by mini_fish (`range_rover`)
- [Jeep Grand Cherokee Trackhawk](https://sketchfab.com/3d-models/f8024595e11c48119877c9c7cc554abc) by David_Holiday (`jeep`)
- [Godiva_Exportable Fixed Static](https://sketchfab.com/3d-models/godiva-exportable-fixed-static-f62e28287c594e19b501248aca1f3d14)
  (fire engine, `fire_engine`) by CallumD
- by David_Holiday: [Cadillac CT5](https://sketchfab.com/3d-models/fee53419bf07472abec92f155de467a7) (`ct5`),
  [Cadillac Escalade 2006](https://sketchfab.com/3d-models/68ec88df589b47e797f35a15fa4e977c) (`escalade`),
  [Chevrolet Tahoe 2007](https://sketchfab.com/3d-models/a11d407e141b4a88b2a424060075e357) (`tahoe`),
  [Chrysler 300](https://sketchfab.com/3d-models/34dc6085b786485db2c8940d4deac7bd) (`c300`),
  [Ford Explorer ST](https://sketchfab.com/3d-models/7245ab8eb82248dfb93493ed9a79e1b1) (`explorer`),
  [Mazda-3](https://sketchfab.com/3d-models/0811f0d3785243a5ad05bd1b84457273) (`mazda3`),
  [Mercedes C200](https://sketchfab.com/3d-models/5f131cdb7b1b487caf62ff16067f5b1c) (`c200`) and
  [Range Rover Sport](https://sketchfab.com/3d-models/31a894c9f1f544fd931b6bb5a0762c7b) (`rrs`)
- [Range Rover](https://sketchfab.com/3d-models/a85ccd028acb406793603ae8b2a5e696) by tosbin (`rr`)
- [Range Rover Evoque](https://sketchfab.com/3d-models/e0bb09118ab84fe0a0530bd0df2fd74a) by minghau (`evoque`)

## Buildings, trees and street furniture

`assets/city/models/` is from [Poly Haven](https://polyhaven.com), CC0:

- by James Ray Cock: [Modular Urban Apartments Facade](https://polyhaven.com/a/modular_urban_apartments_facade),
  [Planter Box 02](https://polyhaven.com/a/planter_box_02), [Utility Box 01](https://polyhaven.com/a/utility_box_01) and
  [Utility Box 02](https://polyhaven.com/a/utility_box_02)
- by Rico Cilliers: [Shrub 02](https://polyhaven.com/a/shrub_02) and, with Rob Tuytel,
  [Jacaranda Tree](https://polyhaven.com/a/jacaranda_tree)
- [Fire Hydrant](https://polyhaven.com/a/fire_hydrant) by Gonçalo Felício,
  [Metal Trash Can](https://polyhaven.com/a/metal_trash_can) by GurJas Studios,
  [Modular Street Seating](https://polyhaven.com/a/modular_street_seating) by Stuart Attenborrow,
  [Street Lamp 01](https://polyhaven.com/a/street_lamp_01) by Josh Dean, [Trashbag](https://polyhaven.com/a/trashbag) by
  Benny Weimer and [Water Manhole Cover](https://polyhaven.com/a/water_manhole_cover) by Raunox

## Road and terrain

US-50 near Kyburz, California. This covers `assets/mountain/` and `smokedrive/data/mountain_road.npz`.

- Road: © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), Open Database License
- Elevation: USGS 3DEP, public domain

`smokedrive/data/mountain_road.npz` and `assets/mountain/mountain_us50.usd` are made from OpenStreetMap data. They are under
the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/), whatever licence the rest of this project
has. We generated `terrain_albedo.png`, next to the stage, for this project. Its colours follow from the steepness of
the terrain.

The roads and the land of the weather scenes are made up.

## Cameras

`nuplan.json` in `smokedrive/data/rigs/` holds the camera numbers of [AlpaSim](https://github.com/NVlabs/alpasim)'s Transfuser
driver (`transfuser_configs.yaml`, Apache License 2.0). `surround.json` was written for this project.

## Driving models

The models and their weights are not part of this repository. You install them yourself, under their own licences. The
licence of AutoVLA allows academic research only. It also forbids passing its code on.

## Code from other projects

- `smokedrive/models/openpilot/worker.py` repeats in numpy how [openpilot](https://github.com/commaai/openpilot) prepares its
  images. This covers the colour conversion of `tools/sim/lib/camerad.py` and the warp of `compile_warp.py`. openpilot is
  Copyright (c) 2018, Comma.ai, Inc., MIT License: [licenses/openpilot.txt](licenses/openpilot.txt).
- `smokedrive/models/simlingo/worker.py` repeats what the agent of [SimLingo](https://github.com/RenzKa/simlingo)
  (`team_code/agent_simlingo.py`) does between the camera image and the model. We changed it to run without CARLA.
  SimLingo is Copyright 2025 Katrin Renz, Chen Long, Elahe Arani, Oleg Sinavski, Apache License 2.0:
  [licenses/SimLingo.txt](licenses/SimLingo.txt).

## Textures

- [Aerial Asphalt 01](https://polyhaven.com/a/aerial_asphalt_01) and [Asphalt 02](https://polyhaven.com/a/asphalt_02) by
  Rob Tuytel, Poly Haven, CC0
- `paint_*_worn.png`, `rock.png` and `assets/highway/steel_galv.png`: synthetic, made for this project
- `assets/highway/`: the skies `kloofendal_48d_partly_cloudy_puresky`, `sunflowers_puresky`, `syferfontein_18d_clear_puresky`,
  `kloppenheim_06_puresky` and `overcast_soil_puresky` are from [Poly Haven](https://polyhaven.com), CC0. So are the photos
  behind the road, ground, concrete (also the sound wall) and wood images. We changed them, for example by taking the sun out of
  the skies. We made the signs and flames for this project.
- `assets/city/images/`: the sky is `kloofendal_48d_partly_cloudy_puresky` from Poly Haven, CC0, without its sun. We made the
  stop sign, the paint and the stains for this project.
- `assets/city/textures/`: from Poly Haven, CC0. By Rob Tuytel: `asphalt_02`, `brown_mud_leaves_01`, `plastered_wall_04`,
  `red_brick_03` and, with Matterfield, `concrete_floor_03`. By Charlotte Baglioni: `concrete_pavement` and, with Dario Barresi,
  `concrete_wall_006`. By Jenelle van Heerden and Sergej Majboroda: `asphalt_04`. By Amal Kumar: `worn_brick_wall`.
- `assets/rain/`: we made the pictures of the roads, ground, house fronts, signs and skies for this project with code. The
  writing on the signs is in DejaVu Sans Bold.
- `assets/snow/`: we made the pictures of the roads, snow, rock, signs and skies for this project with code. The writing on
  the signs is in DejaVu Sans Bold.
- `assets/desert/` and `assets/valley/`: we made the pictures of the roads, ground, mountains, buildings and signs for this
  project with code.

## Loaded from NVIDIA's servers when a scene starts

Trees, shrubs, grasses, rocks, people, the sky of the mountain road and its ground materials come from NVIDIA's libraries.
These are the Omniverse and Isaac Sim asset libraries. We do not
redistribute these files. NVIDIA's licence applies to them.
