# Setup

You need Linux, an NVIDIA RTX GPU with at least 16 GB, Python 3.11 or 3.12 and about 50 GB of disk.
Sections 1 to 3 are enough to drive without a model, and the first run takes about ten minutes.
Section 4 and AlpaSim are only for driving models, which need more disk, RAM and GPU memory.

Isaac Sim, AlpaSim and most of the driving models need their own Python environments. You write their paths into `env.sh`.
Create this file first:

```bash
cp env.sh.example env.sh
```

## 1. Isaac Sim 6.2

1. [Download Isaac Sim 6.2](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/download.html) from NVIDIA.
2. Set `ISAAC_PYTHON` in `env.sh` to its `python.sh`.

### Hardware

These values come from
[NVIDIA's requirements](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html) and from our own runs.

- **GPU:** You need an NVIDIA card with ray-tracing cores, RTX 4080 or better. L40 and L40S work too. A100 and H100 do not work.
- **GPU memory:** The simulator and the smoke need at least 16 GB. Driving models need more on top of that. We used 48 GB
  cards.
- **RAM:** The mountain scenes take up to 60 GB. The highway scenes take less than 25 GB. Driving models need more on top of
  that.
- **Disk:** You need 50 GB, plus space for the driving models.

### On a cluster without Docker

You can use Singularity or Apptainer instead.

1. Load it first if your cluster needs that. The command is `module load singularity`, or on some clusters `apptainer` or
   `singularityce`. Do this in your job scripts too.
2. Make the image once:

   ```bash
   singularity pull docker://nvcr.io/nvidia/isaac-sim:6.2.0
   ```

3. Set these values in `env.sh`:

   ```bash
   export ISAAC_IMAGE=/path/to/isaac-sim_6.2.0.sif
   export ISAAC_CACHE=/tmp/$USER/isaac_cache
   export ISAAC_PYTHON=/path/to/driving-through-weather/tools/isaac_container.sh
   ```

Read NVIDIA's license terms for Isaac Sim before you use the script. The script accepts them for you (`ACCEPT_EULA=Y`). It does
not agree to NVIDIA's data collection. If you want to agree, `export PRIVACY_CONSENT=Y`. The script looks for the NVIDIA driver
libraries in `/usr/lib64`.

### Downloads during a run

Each run loads the trees, plants and sky from NVIDIA's public server, so you need internet access. If `simulator.log` says
`Unable to open asset`, a download failed. You can then just run it again. The first run is slow because it compiles shaders.

## 2. Python

AlpaSim needs Python 3.11 or 3.12.

1. Make an environment with one of these versions:

   ```bash
   python3.12 -m venv ~/smokedrive-env
   source ~/smokedrive-env/bin/activate
   pip install torch numpy scipy opencv-python pillow huggingface_hub
   ```

2. Set `DRIVER_PYTHON` in `env.sh` to the Python of this environment.
3. Keep the environment activated, because `run.py` and `score.py` use whatever `python` you call.

If your system has no Python 3.12, [uv](https://docs.astral.sh/uv/) can get it: `uv venv --seed --python 3.12 ~/smokedrive-env`.

This is enough to drive without a model.

### AlpaSim, only for driving models

Driving models also need [AlpaSim](https://github.com/NVlabs/alpasim), because we use its controller to steer the car. AlpaSim
makes its own environment (10 GB or more). That environment contains everything from above.

1. Install AlpaSim:

   ```bash
   deactivate                      # or AlpaSim's setup installs into the environment above
   git clone https://github.com/NVlabs/alpasim ../alpasim
   cd ../alpasim
   git checkout affc2ea            # the version we tested; 8f5b894 also worked
   source setup_local_env.sh       # needs uv and Rust (rustup.rs), but not Docker
   cd ../driving-through-weather
   source ../alpasim/.venv/bin/activate
   ```

2. Set `DRIVER_PYTHON` to the full path of `alpasim/.venv/bin/python`.

### Tests

1. Run `pip install pytest`.
2. Run `python -m pytest`.

The tests need no GPU. They import torch and the other packages above.

## 3. Assets

The roads, buildings, vehicles and textures (1.8 GB) are in `code_assets.zip` on
[Hugging Face](https://huggingface.co/datasets/Mi3-Lab/driving-through-weather). Download the file and unpack it in this folder:

```bash
hf download Mi3-Lab/driving-through-weather code_assets.zip --repo-type dataset --local-dir .
unzip code_assets.zip
```

You should then have these folders. If you put them somewhere else, point `SMOKEDRIVE_ASSETS` to them.

```
assets/mountain/     mountain_us50.usd, terrain_albedo.png
assets/highway/      images of the road, ground, signs, sky and flames
assets/city/         buildings, trees and street furniture, and images of the streets and the sky
assets/vehicles/     the cars and the fire engine, .usd files and textures/
assets/textures/     asphalt, road paint and rock
```

The sources of the 3D models and textures are in [ATTRIBUTION.md](ATTRIBUTION.md).

The weather scenes (81 to 106) use the same vehicles. They also need pictures of their own roads, signs and skies. Those are
in `weather_assets.zip` in the same place:

```bash
hf download Mi3-Lab/driving-through-weather weather_assets.zip --repo-type dataset --local-dir .
unzip weather_assets.zip
```

```
assets/snow/         road, snow, rock, signs and skies of the winter roads
assets/rain/         roads, ground, house fronts, signs and skies of the rain roads
assets/desert/       images of the road, ground and signs of the desert interstate
assets/valley/       images of the road, ground, buildings and signs of the farm road
```

A snow scene needs about 20 GB of RAM without a driving model. To try one, run `python run.py --scene 90 --condition clear`.

## First run

This run needs no driving model and takes about ten minutes:

```bash
source env.sh
python run.py --scene 25 --condition smoke
python score.py runs
```

If something breaks, check `simulator.log` and `driver.log` in the run folder. Once AlpaSim is set up, you can check it with
`--driver constant_speed`. There is also a much simpler controller, `--controller bicycle`. Use it only for testing.

## 4. Driving models

This section is only for driving models.

1. Install only the models that you care about.
2. Follow the instructions in the repository of each model.
3. Fill in its paths in `env.sh`. The comments there say which files should be where.

| Model | Repository | Version we used |
|---|---|---|
| Alpamayo 1.5 | comes with AlpaSim; weights `nvidia/Alpamayo-1.5-10B` (access on request) | code 36aeb4c, weights b12f967 |
| Alpamayo 2 Edge | [NVlabs/alpamayo2-edge](https://github.com/NVlabs/alpamayo2-edge), weights `nvidia/Alpamayo2-Edge` | code 02f55a7, weights b92b6aa |
| AutoVLA | [ucla-mobility/AutoVLA](https://github.com/ucla-mobility/AutoVLA) | `AutoVLA_PDMS_89.ckpt` |
| ORION | [xiaomi-mlab/Orion](https://github.com/xiaomi-mlab/Orion), weights `poleyzdk/Orion` | code 657f3cf |
| Qwen-Drive | weights `Qwen/Qwen-Drive-1.0-4B` with its `qwen_drive` package | 28484089 |
| ReCogDrive | [xiaomi-research/recogdrive](https://github.com/xiaomi-research/recogdrive) | the 2B model with the RL planner (`ReCogDrive_Diffusion_Planner_2B_RL.ckpt`) |
| SimLingo | [RenzKa/simlingo](https://github.com/RenzKa/simlingo), weights `RenzKa/simlingo` | epoch 13 |
| openpilot | [commaai/openpilot](https://github.com/commaai/openpilot) | tag v0.11.2 |

### SimLingo

1. Run `git clone https://github.com/RenzKa/simlingo $SIMLINGO_ROOT/repo`.
2. Skip `setup_carla.sh`, because you do not need CARLA.
3. Make its conda environment from `environment.yaml`.
4. Then install `torch` and `flash-attn` as its README says.
5. Set `SIMLINGO_PYTHON` to the Python of this environment.

We tested code 743b243.

### ORION

ORION uses code from [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive) and the Python files of a CARLA release. CARLA
itself does not start. The config of ORION expects the repository under the name `Bench2DriveZoo`. Make this link:

```bash
mkdir $ORION_ROOT/shim && ln -s ../repo $ORION_ROOT/shim/Bench2DriveZoo
```

ORION needs about 29 GB of GPU memory and 33 GB of RAM. Give it two GPUs for the mountain scenes (`CUDA_VISIBLE_DEVICES=0,1`).

### ReCogDrive

ReCogDrive imports the [nuPlan devkit](https://github.com/motional/nuplan-devkit). You do not need nuPlan data.

### Qwen-Drive

Qwen-Drive compiles two CUDA operators when you first use it. Set `QWENDRIVE_CUDA_HOME` to a CUDA toolkit. Once Qwen-Drive has
stopped, it may stay stopped. Its plans then begin with about two seconds of standing still. The next plan arrives before the
car would move.

### openpilot

openpilot has no navigation, so at a junction in the city it just drives straight on. It runs on the CPU. Put
`driving_supercombo.onnx` from `selfdrive/modeld/models` into `$OPENPILOT_ROOT/models_v0.11.2/`. The file is stored with
git-lfs.
