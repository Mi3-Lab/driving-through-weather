"""Run driving scenes in closed loop.

    python run.py --list
    python run.py --scene 02 --condition smoke --driver prudent
    python run.py --scene 90 --condition clear overcast_snowfall --driver prudent
    python run.py --scene paper --condition clear smoke --driver alpamayo --seed 0 1 2

Each run gets its own folder, <out>/<driver>/<scene>/<condition>_s<seed>. It starts two processes: the simulator (Isaac
Sim) and the driver (smoke or weather, model and controller). Set CUDA_VISIBLE_DEVICES=0,1 to give each process its own
GPU. Runs that are already finished are skipped, so the same command can be repeated after an interruption.
"""

import argparse
import importlib
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

from smokedrive.config import FRONT_CAMERA, SURROUND_FRONT, RunConfig
from smokedrive.drivers.registry import DRIVERS
from smokedrive.paths import REPO, assets, required_setting
from smokedrive.scenes import conditions_of, scene_name, scene_table
from smokedrive.sim.scripted_drivers import SCRIPTED_DRIVERS
from smokedrive.smoke.levels import LEVEL_NAMES
from smokedrive.weather.conditions import WEATHER


def main():
    """Read the command line and run everything that was asked for."""
    args = parse_arguments()
    if args.list:
        return print_choices()
    check_installation(args)
    check_settings(args)
    failed = [config.run_dir for config in requested_runs(args) if not execute(config)]
    if failed:
        sys.exit("failed runs:\n  " + "\n  ".join(failed))


def parse_arguments() -> argparse.Namespace:
    """Set up the command line options and check that they make sense together."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="show all scenes, conditions and drivers")
    parser.add_argument(
        "--scene",
        nargs="+",
        default=["paper"],
        help='numbers or names, "paper" (the 18 of the paper), "all" (all with smoke) or "weather" (all with weather)',
    )
    parser.add_argument(
        "--condition", nargs="+", default=["smoke"], help='see --list; "all" for every condition that a scene has'
    )
    parser.add_argument("--driver", default="prudent", choices=[*SCRIPTED_DRIVERS, *DRIVERS])
    parser.add_argument("--seed", nargs="+", type=int, default=[0])
    parser.add_argument(
        "--look", default="dataset", choices=("dataset", "paper"), help="like the videos, or like in the paper"
    )
    parser.add_argument(
        "--controller",
        default="mpc",
        choices=("mpc", "bicycle"),
        help="what follows the plans of a model: AlpaSim's controller or a simple built-in one",
    )
    parser.add_argument(
        "--duration", type=float, default=45.0, help="longest run in seconds (highway scenes end after about 20)"
    )
    parser.add_argument(
        "--all-cameras", action="store_true", help="save the images of all cameras, not only the front one"
    )
    parser.add_argument("--out", type=Path, default=REPO / "runs")
    args = parser.parse_args()
    if len(args.scene) > 1 and {"all", "paper", "weather"} & set(args.scene):
        parser.error('use "all", "paper" or "weather" alone, or give numbers and names')
    try:
        scenes = expand_scenes(args.scene)
    except ValueError as error:
        parser.error(str(error))
    if args.list:
        return args
    for scene in scenes:
        for condition in set(expand_conditions(args.condition, scene)) - set(conditions_of(scene)):
            sys.exit(f"{scene} has no condition {condition!r}, only: {' '.join(conditions_of(scene))}")
    levels = [condition for condition in args.condition if condition in (*LEVEL_NAMES, "all")]
    if levels and args.look == "paper":
        parser.error(f"{' '.join(levels)}: these smoke levels do not exist with --look paper")
    if args.look == "paper" and families(args) != {"mountain"}:
        parser.error("--look paper only exists for the scenes on the mountain road")
    return args


def check_installation(args: argparse.Namespace):
    """Stop early with a clear message if Isaac Sim or the 3D models are missing."""
    required_setting("ISAAC_PYTHON")
    # the country road uses the images and plants of two others, and roads with the same weather share theirs
    folders = {
        "country": {"highway", "city"},
        "forest": {"rain"},
        "city_rain": {"rain"},
        "alpine": {"snow"},
        "prairie": {"snow"},
    }
    needed = {"vehicles"}.union(*(folders.get(family, {family}) for family in families(args)))
    for folder in sorted(needed):
        if not (assets() / folder).is_dir():
            sys.exit(f'{assets() / folder} is missing; see "Assets" in docs/SETUP.md')


def check_settings(args: argparse.Namespace):
    """Stop before the first run if Isaac Sim, a GPU or a setting of the model is missing."""
    python = os.environ["ISAAC_PYTHON"]
    if not (Path(python).is_file() or shutil.which(python)):
        sys.exit(f"ISAAC_PYTHON points to {python}, which does not exist")
    gpus = visible_gpus()
    if not gpus:
        sys.exit("no GPU is visible: CUDA_VISIBLE_DEVICES is empty")
    if not all(gpu.isdigit() for gpu in gpus):
        sys.exit(f"CUDA_VISIBLE_DEVICES has to list GPUs by number, such as 0 or 0,1, not {','.join(gpus)}")
    for setting in DRIVERS[args.driver].settings if args.driver in DRIVERS else ():
        required_setting(setting)


def families(args: argparse.Namespace) -> set[str]:
    """Get the kinds of road of all scenes that were asked for."""
    requested = expand_scenes(args.scene)
    return {row["family"] for row in scene_table() if row["name"] in requested}


def requested_runs(args: argparse.Namespace) -> Iterator[RunConfig]:
    """Go through every combination of seed, scene and condition that was asked for."""
    cameras = DRIVERS[args.driver].rendered_cameras() if args.driver in DRIVERS else SURROUND_FRONT
    template = RunConfig(
        run_dir="",
        scene="",
        driver=args.driver,
        look=args.look,
        controller=args.controller,
        duration=args.duration,
        cameras=cameras,
        video_cameras=cameras if args.all_cameras else [FRONT_CAMERA],
    )
    for seed in args.seed:
        for scene in expand_scenes(args.scene):
            for condition in expand_conditions(args.condition, scene):
                folder = args.out.resolve() / args.driver / scene / f"{condition}_s{seed}"
                yield replace(template, run_dir=str(folder), scene=scene, condition=condition, seed=seed)


def expand_scenes(requested: list[str]) -> list[str]:
    """Turn "paper", "all", "weather", numbers or names into a list of scene names."""
    if requested == ["all"]:
        return [row["name"] for row in scene_table() if row["family"] not in WEATHER]
    if requested == ["weather"]:
        return [row["name"] for row in scene_table() if row["family"] in WEATHER]
    if requested == ["paper"]:
        return [row["name"] for row in scene_table() if row["paper"] == "yes"]
    return [scene_name(scene) for scene in requested]


def expand_conditions(requested: list[str], scene: str) -> list[str]:
    """Turn "all" into the list of conditions that a scene has."""
    return list(conditions_of(scene)) if requested == ["all"] else requested


def execute(config: RunConfig) -> bool:
    """Do one run, unless it is already done, and tell whether it finished."""
    folder = Path(config.run_dir)
    if (folder / "summary.json").exists():
        saved = RunConfig.load(folder) if (folder / "run.json").exists() else None
        if not saved or replace(saved, run_dir=config.run_dir) != config:
            sys.exit(f"{folder} was made with other settings. See run.json. Use another --out folder, or delete it.")
        print(f"already done: {folder}")
        return True
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    config.save()
    print(f"running {folder}", flush=True)
    run_processes(folder)
    done = (folder / "summary.json").exists()
    print(f"{'done' if done else 'FAILED, see simulator.log and driver.log in'} {folder}", flush=True)
    return done


def run_processes(folder: Path):
    """Start the driver and the simulator, then wait until the simulator is done or the driver has crashed."""
    simulator_gpu, driver_gpu = choose_gpus()
    processes = []
    try:
        driver_python = os.environ.get("DRIVER_PYTHON") or sys.executable
        driver = start(driver_python, "driver", folder, {"CUDA_VISIBLE_DEVICES": driver_gpu})
        processes.append(driver)
        # Isaac Sim lists all GPUs, whatever CUDA_VISIBLE_DEVICES says, so it is told the number instead
        simulator = start(required_setting("ISAAC_PYTHON"), "simulator", folder, {"SMOKEDRIVE_GPU": simulator_gpu})
        processes.append(simulator)
        while simulator.poll() is None and driver.poll() in (None, 0):
            time.sleep(1)
    finally:
        for process in reversed(processes):
            wait_or_kill(process)


def start(python: str, name: str, folder: Path, gpu_setting: dict) -> subprocess.Popen:
    """Start one of the two processes and write what it prints to a log file."""
    environment = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    environment.update(gpu_setting, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    command = [python, "-u", str(REPO / "bin" / f"{name}.py"), str(folder)]
    with open(folder / f"{name}.log", "w") as log:
        return subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def wait_or_kill(process: subprocess.Popen, patience: float = 20):
    """Give a process some time to finish by itself, then kill it and everything it started."""
    try:
        process.wait(timeout=patience)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=patience)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def visible_gpus() -> list[str]:
    """List the GPUs that we may use."""
    return [gpu for gpu in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",") if gpu]


def choose_gpus() -> tuple[str, str]:
    """Pick the GPU for the simulator and the one for the driver."""
    visible = visible_gpus()
    return visible[0], visible[1] if len(visible) > 1 else visible[0]


def print_choices():
    """Print all scenes, conditions and drivers."""
    families_of_scenes = {row["family"] for row in scene_table()}
    modules = [importlib.import_module(f"smokedrive.scenes.{family}") for family in families_of_scenes]
    titles = {name: script.title for module in modules for name, script in module.SCENES.items()}
    print("scenes")
    for row in scene_table():
        print(f"  {row['number']:>3}  {row['name']:48} {titles[row['name']]}")
    groups = {}
    for row in scene_table():
        groups.setdefault(conditions_of(row["name"]), []).append(int(row["number"]))
    for conditions, numbers in groups.items():
        print(f"conditions of scenes {as_ranges(numbers)}\n  " + "  ".join(conditions))
    print("scripted drivers\n  " + "  ".join(SCRIPTED_DRIVERS))
    print("models")
    for name, entry in DRIVERS.items():
        print(f"  {name:16} {entry.title}")


def as_ranges(numbers: list[int]) -> str:
    """Write rising numbers as ranges, for example "1 to 18, 52 to 57"."""
    ranges = []
    for number in numbers:
        if ranges and number == ranges[-1][1] + 1:
            ranges[-1][1] = number
        else:
            ranges.append([number, number])
    return ", ".join(str(first) if first == last else f"{first} to {last}" for first, last in ranges)


if __name__ == "__main__":
    main()
