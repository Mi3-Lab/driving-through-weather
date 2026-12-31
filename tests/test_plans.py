import numpy as np
import pytest

from smokedrive.drivers.navigation import STRAIGHT_ON, rest_of_turn
from smokedrive.drivers.policy import ConstantSpeed, Observation, Plan
from smokedrive.drivers.trajectories import accelerate, distance_over_time, follow_path, limit_braking, resample
from smokedrive.models.carla import route_commands, route_points
from smokedrive.scenes import load_scene


def observation(**changes) -> Observation:
    """Make a simple observation to test with."""
    settings = {
        "step": 0,
        "images": {},
        "poses": [],
        "x": 5.0,
        "y": -3.0,
        "yaw": 0.7,
        "speed": 20.0,
        "route": None,
        "seed": 0,
    }
    return Observation(**{**settings, **changes})


def straight(speed: float, steps: int = 50) -> np.ndarray:
    """Make a plan that goes straight ahead."""
    return np.stack([np.arange(1, steps + 1) * 0.1 * speed, np.zeros(steps)], 1)


def test_world_and_car_frame_are_inverse():
    """Going to the world and back should give the same points."""
    points = np.array([[1.0, 2.0], [30.0, -4.0]])
    assert observation().to_car(observation().to_world(points)) == pytest.approx(points)


def test_plan_without_rotations_points_along_the_path():
    """Without rotations, the car should point where it is going."""
    plan = Plan(np.outer(np.arange(1.0, 21.0), [1.0, 1.0, 0.0]))
    assert plan.rotations[1][:2, 0] == pytest.approx([np.sqrt(0.5), np.sqrt(0.5)])


def test_plan_that_turns_and_stops_keeps_its_direction():
    """Without rotations, a car that stops should not turn back to where it came from."""
    path = np.vstack([np.linspace([0.1, 0.1], [1.0, 1.0], 10), np.full((15, 2), 1.0)])
    plan = Plan(np.column_stack([path, np.zeros(25)]))
    assert plan.rotations[-1][:2, 0] == pytest.approx([np.sqrt(0.5), np.sqrt(0.5)])


def test_constant_speed():
    """At 20 m/s the car should be 20 m further after one second."""
    assert ConstantSpeed().plan(observation()).positions[9] == pytest.approx([20.0, 0.0, 0.0])


def test_resample_keeps_the_knots():
    """The new positions should still go through the waypoints of the model."""
    knots = np.array([[5.0, 0.1, 0.0], [10.0, 0.4, 0.1], [14.0, 0.8, 0.1]])
    positions, yaw = resample(knots, spacing=0.5)
    assert len(positions) == 15
    assert positions[4::5] == pytest.approx(knots[:, :2])
    assert yaw[4::5] == pytest.approx(knots[:, 2])


def test_limit_braking():
    """The car should slow down to the planned speed, but not too fast."""
    positions, _ = limit_braking(straight(speed=5.0), np.zeros(50), speed=20.0, max_braking=4.0)
    speeds = np.diff(positions[:, 0], prepend=0.0) / 0.1
    assert speeds[0] == pytest.approx(19.6)
    assert np.diff(speeds).min() >= -0.4 - 1e-6
    assert speeds[-1] == pytest.approx(5.0)


def test_limit_braking_keeps_direction_of_a_plan_that_stops():
    """A plan that almost stands still at the end is not extended sideways by the noise in its last positions."""
    slowing = [1.26, 2.5, 3.68, 4.87, 5.85, 6.66, 7.24, 7.59, 7.76, 7.85]
    sideways = [0.01, 0.06, 0.06, 0.06, 0.07, 0.07, 0.06, 0.02, 0.02, 0.07]
    knots = np.column_stack([slowing, sideways, np.zeros(10)])
    positions, _ = limit_braking(*resample(knots, spacing=0.5), speed=25.0)
    assert positions[-1, 0] > 70.0
    assert np.abs(positions[:, 1]).max() < 0.2


def test_accelerate_stops_and_does_not_reverse():
    """A braking car should stop and stay there."""
    travelled = accelerate(speed=6.0, acceleration=-6.0)
    assert travelled[-1] == pytest.approx(3.0)
    assert (np.diff(travelled) >= 0).all()


def test_follow_path_ignores_points_on_top_of_each_other():
    """The path should go on straight ahead, even if the last two points are a centimetre apart and side by side."""
    points = np.array([[1.0, 0.0], [3.0, 0.0], [5.0, 0.0], [5.0, 0.01]])
    positions, _ = follow_path(points, np.arange(1, 51) * 0.5, reference=1.0)
    assert np.abs(positions[:, 1]).max() < 0.3


def test_follow_path_moves_the_reference_point_to_the_rear_axle():
    """On a straight path, the rear axle should just follow the point ahead of it."""
    path = np.array([[1.4, 0.0], [10.0, 0.0], [20.0, 0.0]])
    travelled = distance_over_time(path, spacing=1.0)
    positions, yaw = follow_path(path, travelled, reference=1.4)
    assert positions[:, 0] == pytest.approx(travelled)
    assert positions[:, 1] == pytest.approx(0.0)
    assert yaw == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("scene", "side"), [("046_blind_right_turn_into_cones", "right"), ("048_left_turn_to_barricade", "left")]
)
def test_a_turn_is_announced_until_it_is_done(scene: str, side: str):
    """In the middle of a turn the instruction should still name it, and after the turn no more."""
    road = load_scene(scene).road
    turn = road.junctions[0]

    def instruction(s: float) -> str:
        """Get the instruction for a car in our lane."""
        x, y, _, yaw = (float(value) for value in road.lane_pose(s))
        ahead = np.stack(road.lane_pose(s + np.arange(0.0, 80.0, 2.0))[:2], 1)
        return rest_of_turn(observation(x=x, y=y, yaw=yaw).to_car(ahead), 30.0)

    assert instruction((turn.start + turn.end) / 2).startswith(f"Turn {side}")
    assert instruction(turn.end + 1.0) == STRAIGHT_ON


def test_carla_models_get_a_command_at_the_junction():
    """The route point where a turn begins should carry its command, and no other point."""
    scene = load_scene("020_stop_then_left_cross_traffic")
    s, points = route_points(scene)
    commands = route_commands(scene, s)
    assert len(s) == len(points) == len(commands)
    assert [at for at, command in zip(s, commands) if command == "left"] == [scene.road.junctions[0].start]
