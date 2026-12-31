"""Messages between processes: simulator <-> driver, and driver <-> model.

Each of them runs in its own Python installation, often with different numpy versions, whose arrays cannot be exchanged
directly. Messages are dictionaries of built-in types and numpy arrays; the arrays are sent as raw bytes.
"""

import os
import secrets
import time
from collections.abc import Callable
from multiprocessing.connection import Client, Connection, Listener

import numpy as np

from smokedrive.config import RunConfig

HOST = "127.0.0.1"
LOADING_TIME = 1800  # seconds to wait for the driver; large models take minutes to load


def send(connection: Connection, message: dict):
    """Send a message to the other process."""
    connection.send(_encode(message))


def receive(connection: Connection) -> dict:
    """Wait for the next message from the other process."""
    return _decode(connection.recv())


class DriverConnection:
    """The simulator's end of the connection to the driver process."""

    def __init__(self, config: RunConfig):
        """Wait until the driver process is up, then connect to it."""
        # The driver process opens a port and writes its number to this file.
        port_file = config.path("port")
        deadline = time.time() + LOADING_TIME
        while not port_file.exists():
            if time.time() > deadline:
                raise TimeoutError("the driver process did not start; see driver.log in the run folder")
            time.sleep(1)
        key = config.path("key").read_bytes()
        self.connection = Client((HOST, int(port_file.read_text())), authkey=key)

    def request(self, message: dict) -> dict:
        """Send a message to the driver and wait for the answer."""
        send(self.connection, message)
        reply = receive(self.connection)
        if "error" in reply:
            raise RuntimeError(f"the driver process failed: {reply['error']}")
        return reply

    def close(self):
        """Tell the driver that the run is over."""
        send(self.connection, {"cmd": "close"})


def serve(config: RunConfig, handle: Callable):
    """Answer the simulator until it closes the connection."""
    key = write_key(config)
    with Listener((HOST, 0), authkey=key) as listener:
        temporary = config.path("port.tmp")
        temporary.write_text(str(listener.address[1]))
        temporary.rename(config.path("port"))
        with listener.accept() as connection:
            while True:
                message = receive(connection)
                if message["cmd"] == "close":
                    return
                try:
                    reply = handle(message)
                except Exception as error:
                    send(connection, {"error": repr(error)})
                    raise
                send(connection, reply)


def write_key(config: RunConfig) -> bytes:
    """Make a new random key for this run, in a file that only its owner can read."""
    # Others on a shared machine can reach the port, and what arrives there is unpickled.
    key, path = secrets.token_bytes(32), config.path("key")
    path.unlink(missing_ok=True)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
        file.write(key)
    return key


def _encode(value):
    """Turn numpy arrays into raw bytes so that any numpy version can read them."""
    if isinstance(value, np.ndarray):
        return {"__array__": (value.dtype.str, value.shape, value.tobytes())}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _encode(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(v) for v in value]
    return value


def _decode(value):
    """Undo _encode."""
    if isinstance(value, dict):
        if "__array__" in value:
            dtype, shape, data = value["__array__"]
            return np.frombuffer(data, dtype).reshape(shape).copy()  # writable, which torch wants
        return {key: _decode(v) for key, v in value.items()}
    if isinstance(value, list):
        return [_decode(v) for v in value]
    return value
