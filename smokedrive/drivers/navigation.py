"""Navigation instructions, for models that expect one."""

import numpy as np

from smokedrive.drivers.policy import Observation

SHARP_BEND, GENTLE_BEND = 30.0, 10.0  # degrees
LOOK_AHEAD = 40.0  # metres
STRAIGHT_ON = "Continue straight"


def instruction(observation: Observation, turn_angle: float) -> str:
    """Describe the road ahead in words, for example "Turn left in 20m", with AlpaSim's own rule."""
    from alpasim_driver.models.nav_text import route_to_nav_text

    route = np.column_stack([observation.route, np.zeros(len(observation.route))])
    text = route_to_nav_text(route, turn_angle_deg=turn_angle) or STRAIGHT_ON
    if text == STRAIGHT_ON and observation.in_turn:
        return rest_of_turn(observation.route, turn_angle)
    return text


def rest_of_turn(route: np.ndarray, turn_angle: float) -> str:
    """Describe the rest of a turn at a junction. AlpaSim's rule only finds turns that start further ahead."""
    steps = np.diff(route, axis=0)
    angle = np.arctan2(steps[:, 1], steps[:, 0])
    distance = np.linalg.norm(route[1:], axis=1)
    turns = (np.abs(angle) > np.radians(turn_angle)) & (distance >= 1.0) & (distance <= LOOK_AHEAD)
    if not turns.any():
        return STRAIGHT_ON
    first = int(np.argmax(turns))
    return f"Turn {'left' if angle[first] > 0 else 'right'} in {max(1, round(float(distance[first])))}m"


def direction(observation: Observation) -> str:
    """Get the direction of the road ahead: "left", "straight" or "right"."""
    text = instruction(observation, GENTLE_BEND)
    return next((side for side in ("left", "right") if text.startswith(f"Turn {side}")), "straight")
