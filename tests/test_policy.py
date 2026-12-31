import numpy as np
import pytest

from smokedrive.config import RunConfig
from smokedrive.drivers.policy import Plan, Policy
from smokedrive.drivers.server import DriverServer


def straight(points: int = 20, columns: int = 3) -> np.ndarray:
    """Make the positions of a plan that goes straight ahead."""
    positions = np.zeros((points, columns))
    positions[:, 0] = np.arange(1, points + 1)
    return positions


def test_two_seconds_are_enough():
    """The shortest plan that the controller can use."""
    assert Plan(straight()).rotations.shape == (20, 3, 3)


@pytest.mark.parametrize(
    ("positions", "message"),
    [
        (straight(columns=2), "x, y and z"),
        (straight(points=5), "at least 20 points"),
        (np.full((20, 3), np.nan), "NaN"),
    ],
)
def test_wrong_plan_is_refused(positions: np.ndarray, message: str):
    """Each mistake should get its own clear sentence."""
    with pytest.raises(ValueError, match=message):
        Plan(positions)


def test_wrong_rotations_are_refused():
    """There has to be one finite rotation for each point."""
    with pytest.raises(ValueError, match="rotations"):
        Plan(straight(), np.zeros((3, 3, 3)))


class Returns(Policy):
    """A model that returns whatever it is given."""

    cameras = []
    image_history = 1

    def __init__(self, result):
        """Remember what to return."""
        self.result = result

    def plan(self, observation):
        """Return it."""
        return self.result


def server(folder, result) -> DriverServer:
    """Set up a driver process without a GPU."""
    config = RunConfig(str(folder), "002_straight_stalled_car", controller="bicycle", cameras=[])
    return DriverServer(config, Returns(result), device="cpu")


def message() -> dict:
    """What the simulator sends for one step."""
    car = {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0, "speed": 20.0}
    return {"car": car, "poses": [], "seed": 0}


def test_a_model_has_to_return_a_plan(tmp_path):
    """An array is not a plan."""
    with pytest.raises(TypeError, match="has to return a Plan"):
        server(tmp_path, straight()).make_plan(message())


def test_numpy_numbers_in_notes_can_be_logged(tmp_path):
    """Models often put numpy numbers into their notes."""
    plan = Plan(straight(), notes={"brake": np.float32(0.5), "path": np.zeros(2)})
    driver = server(tmp_path, plan)
    driver.write_log(0.0, {}, {"next_state": None, "seconds": 0.0}, plan)
    assert '"brake": 0.5' in (tmp_path / "driver_log.jsonl").read_text()
