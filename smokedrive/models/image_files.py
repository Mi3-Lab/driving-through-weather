"""Images as files, for models whose code only reads files."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image


class ImageFiles:
    """Writes each image once and deletes it when it is not used any more."""

    def __init__(self, folder: Path):
        """Create the folder for the images."""
        self.folder = Path(folder)
        self.folder.mkdir(exist_ok=True)
        self.written = {}

    def paths(self, images: dict, ages: Sequence[int]) -> dict[str, list[str]]:
        """Write the images a model asks for, delete old ones and return the file paths of each camera."""
        paths = {}
        for camera, history in images.items():
            paths[camera] = [self._write(camera, *history[-1 - age]) for age in ages]
            oldest = history[0][0]
            for key in [key for key in self.written if key[0] == camera and key[1] < oldest]:
                self.written.pop(key).unlink()
        return paths

    def _write(self, camera: str, timestamp: int, image: np.ndarray) -> str:
        """Write one image, unless it was written before."""
        key = (camera, timestamp)
        if key not in self.written:
            self.written[key] = self.folder / f"{camera}_{timestamp // 1000:08d}ms.jpg"
            Image.fromarray(image).save(self.written[key], quality=95, subsampling=0)
        return str(self.written[key])
