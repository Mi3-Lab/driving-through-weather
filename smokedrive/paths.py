"""Where things are on this machine. Everything that differs between machines comes from env.sh."""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"


def assets() -> Path:
    """Find the folder with the 3D models and textures."""
    return Path(os.environ.get("SMOKEDRIVE_ASSETS") or REPO / "assets")


def required_setting(name: str) -> str:
    """Read a setting from env.sh and stop if it is missing."""
    if not os.environ.get(name):
        sys.exit(f"{name} is not set. Copy env.sh.example to env.sh. Fill it in. Then run `source env.sh`.")
    return os.environ[name]
