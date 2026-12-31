"""Runs a driving model in a Python installation of its own.

Most models pin versions of PyTorch and Transformers that exclude each other. So each model is split in two files:
policy.py runs in the driver process and prepares inputs and outputs, worker.py loads the model in the model's own
environment.

In policy.py:   model = ModelProcess("smokedrive.models.orion.worker", python=...)
                result = model.plan(speed=..., images=...)
In worker.py:   class Model with the method plan(self, speed, images), which returns a dictionary
"""

from __future__ import annotations  # for Python 3.8, which ORION's own instructions install

import importlib
import os
import subprocess
import sys
import traceback
from collections.abc import Callable, Sequence
from multiprocessing import Pipe
from multiprocessing.connection import Connection

from smokedrive.connection import receive, send
from smokedrive.paths import REPO

# These belong to the environment of the driver process and would confuse the other one.
NOT_INHERITED = ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")


class ModelProcess:
    """Starts a worker; every method called on this object runs in the worker."""

    def __init__(
        self,
        module: str,
        python: str,
        paths: Sequence[str] = (),
        folder: str | None = None,
        environment: dict | None = None,
    ):
        """Start the worker in the model's own Python and wait until the model is loaded."""
        inherited = {k: v for k, v in os.environ.items() if k not in NOT_INHERITED}
        environment = {
            **inherited,
            "PATH": os.pathsep.join([os.path.dirname(python), inherited["PATH"]]),
            "TOKENIZERS_PARALLELISM": "false",
            **(environment or {}),
            "PYTHONPATH": os.pathsep.join(str(path) for path in (*paths, REPO)),
        }
        self.connection, other_end = Pipe()
        self.process = subprocess.Popen(
            [str(python), "-u", "-m", "smokedrive.drivers.worker", module, str(other_end.fileno())],
            pass_fds=[other_end.fileno()],
            env=environment,
            cwd=folder or REPO,
        )
        other_end.close()
        self._receive()  # wait until the model is loaded

    def __getattr__(self, method: str) -> Callable:
        """Make every method of the worker's model available here."""

        def call(**arguments):
            """Run the method in the worker."""
            send(self.connection, {"method": method, "arguments": arguments})
            return self._receive()

        return call

    def _receive(self):
        """Wait for the worker's answer and raise an error if it failed."""
        try:
            reply = receive(self.connection)
        except EOFError:
            raise RuntimeError(f"the model process ended with code {self.process.wait()}; see driver.log") from None
        if "error" in reply:
            raise RuntimeError(f"the model process failed: {reply['error']}")
        return reply["result"]

    def close(self):
        """Close the connection, which ends the worker."""
        self.connection.close()
        self.process.wait(timeout=60)


def main(module: str, file_descriptor: str):
    """Load the model and run whatever the driver process asks for."""
    connection = Connection(int(file_descriptor))
    try:
        model = importlib.import_module(module).Model()
        send(connection, {"result": None})
        while True:
            request = receive(connection)
            send(connection, {"result": getattr(model, request["method"])(**request["arguments"])})
    except EOFError:
        return  # the driver process has closed the connection
    except Exception as error:
        traceback.print_exc()
        send(connection, {"error": repr(error)[:2000]})
        sys.exit(1)


if __name__ == "__main__":
    main(*sys.argv[1:])
