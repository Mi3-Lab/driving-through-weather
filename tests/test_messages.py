import stat
import threading
import time
from multiprocessing import AuthenticationError, Pipe
from multiprocessing.connection import Client

import numpy as np
import pytest

from smokedrive.config import RunConfig
from smokedrive.connection import HOST, DriverConnection, receive, send, serve, write_key


def test_arrays_survive_the_trip():
    """Arrays should arrive exactly as they were sent, and be writable."""
    here, there = Pipe()
    message = {
        "cmd": "step",
        "image": np.arange(12, dtype=np.uint8).reshape(3, 4),
        "list": [np.float32(1.5), {"a": None}],
    }
    send(here, message)
    received = receive(there)
    assert received["image"].dtype == np.uint8
    assert (received["image"] == message["image"]).all()
    assert received["list"] == [1.5, {"a": None}]
    received["image"][0, 0] = 7  # models may change what they get


def test_each_run_has_its_own_secret_key(tmp_path):
    """The key is random, only its owner can read it, and without it nobody gets in."""
    config = RunConfig(str(tmp_path), "002_straight_stalled_car")
    server = threading.Thread(target=serve, args=(config, lambda message: {"echo": message["n"]}), daemon=True)
    server.start()
    driver = DriverConnection(config)
    assert driver.request({"cmd": "step", "n": 3}) == {"echo": 3}
    driver.close()
    server.join(timeout=10)
    first = (tmp_path / "key").read_bytes()
    assert stat.S_IMODE((tmp_path / "key").stat().st_mode) == 0o600
    assert len(first) == 32 and write_key(config) != first


def test_wrong_key_is_refused(tmp_path):
    """Someone else on the machine cannot connect, and the driver process gives up."""
    config, refused = RunConfig(str(tmp_path), "002_straight_stalled_car"), []

    def wait_for_one():
        """Be the driver process and remember how it ended."""
        try:
            serve(config, lambda message: {})
        except AuthenticationError as error:
            refused.append(error)

    server = threading.Thread(target=wait_for_one, daemon=True)
    server.start()
    while not (tmp_path / "port").exists():
        time.sleep(0.01)
    with pytest.raises(AuthenticationError):
        Client((HOST, int((tmp_path / "port").read_text())), authkey=b"smokedrive")
    server.join(timeout=10)
    assert refused
