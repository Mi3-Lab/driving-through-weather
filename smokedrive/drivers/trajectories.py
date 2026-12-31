"""Turning what the models predict into plans with one position every 0.1 s.

All paths are in the car frame: x forward, y left, origin below the rear axle.
"""

import math

import numpy as np

from smokedrive.config import STEP

PLAN_LENGTH = 5.0  # seconds


def resample(knots: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Turn waypoints (x, y, yaw) into positions and yaw every 0.1 s, without ever running backwards."""
    from scipy.interpolate import PchipInterpolator

    knots = np.asarray(knots, float)
    knot_times = np.arange(len(knots) + 1) * spacing
    times = np.arange(1, round(knot_times[-1] / STEP) + 1) * STEP
    positions = PchipInterpolator(knot_times, np.vstack([[0.0, 0.0], knots[:, :2]]), axis=0)(times)
    return positions, np.interp(times, knot_times, np.unwrap(np.concatenate([[0.0], knots[:, 2]])))


def limit_braking(
    positions: np.ndarray, yaw: np.ndarray, speed: float, max_braking: float = 4.0
) -> tuple[np.ndarray, np.ndarray]:
    """Drive the same path without braking too hard, because the controller swerves when the speed drops suddenly."""
    path = np.vstack([[0.0, 0.0], positions])
    path_yaw = np.concatenate([[0.0], yaw])
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    distance = np.concatenate([[0.0], np.cumsum(lengths)]) + np.arange(len(path)) * 1e-9  # strictly increasing
    times = np.arange(1, len(yaw) + 1) * STEP
    slowest = np.maximum(speed - max_braking * times, 0.0)
    travelled = np.cumsum(np.maximum(lengths / STEP, slowest) * STEP)

    positions = np.stack([np.interp(travelled, distance, path[:, k]) for k in (0, 1)], 1)
    yaw = np.interp(travelled, distance, path_yaw)
    beyond = travelled > distance[-1]
    if beyond.any():
        # Continue where the car points at the end. The last two positions say little when the plan has almost stopped.
        direction = np.array([math.cos(path_yaw[-1]), math.sin(path_yaw[-1])])
        positions[beyond] = path[-1] + (travelled[beyond] - distance[-1])[:, None] * direction
        yaw[beyond] = path_yaw[-1]
    return positions, yaw


def follow_path(points: np.ndarray, travelled: np.ndarray, reference: float) -> tuple[np.ndarray, np.ndarray]:
    """Convert a path for a point `reference` metres ahead of the rear axle into positions and yaw of the rear axle."""
    from scipy.interpolate import PchipInterpolator

    # Points almost on top of each other say nothing about the direction, so leave them out.
    path_points = [points[0]]
    for point in points[1:]:
        if np.linalg.norm(point - path_points[-1]) > 0.5:
            path_points.append(point)
    direction = np.array([1.0, 0.0])
    if len(path_points) > 1:
        direction = (path_points[-1] - path_points[-2]) / np.linalg.norm(path_points[-1] - path_points[-2])
    path_points.append(path_points[-1] + direction * max(200.0, np.max(travelled)))  # continue straight ahead
    points = np.array(path_points)
    distance = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])

    path = PchipInterpolator(distance, points, axis=0)
    tangent = path.derivative()(np.maximum(travelled, 0.05))
    yaw = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
    return path(travelled) - reference * np.stack([np.cos(yaw), np.sin(yaw)], 1), yaw


def distance_over_time(points: np.ndarray, spacing: float, last: int = 1) -> np.ndarray:
    """Work out how far the car has gone every 0.1 s, given points that are `spacing` seconds apart."""
    distance = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    end = (len(points) - 1) * spacing
    end_speed = (distance[-1] - distance[-1 - last]) / (last * spacing)
    times = np.arange(1, round(PLAN_LENGTH / STEP) + 1) * STEP
    within = np.interp(times, np.arange(len(points)) * spacing, distance)
    return np.where(times <= end, within, distance[-1] + end_speed * (times - end))


def accelerate(speed: float, acceleration: float, duration: float = 2.0) -> np.ndarray:
    """Work out how far the car has gone every 0.1 s if it accelerates for a while and then keeps its speed."""
    if acceleration < 0:
        duration = min(duration, speed / -acceleration)  # stop, do not reverse
    times = np.arange(1, round(PLAN_LENGTH / STEP) + 1) * STEP
    t = np.minimum(times, duration)
    end_speed = max(speed + acceleration * duration, 0.0)
    return speed * t + 0.5 * acceleration * t**2 + end_speed * (times - t)


def with_height(positions: np.ndarray) -> np.ndarray:
    """Add a height of zero to flat positions."""
    return np.column_stack([positions, np.zeros(len(positions))])
