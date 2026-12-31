"""Motion and pose of our car."""

import math

import numpy as np

from smokedrive.config import STEP
from smokedrive.scenes.road import Road

WHEELBASE = 2.9
MAX_STEER = 0.6  # rad
STEER_RATE = 0.6  # rad/s
MAX_BRAKE, MAX_ACCELERATION = 8.0, 3.0  # m/s^2
SUBSTEPS, SUBSTEP = 10, 0.01  # one simulation step is integrated in ten parts of 10 ms
GRAVITY = 9.81


class Car:
    """Pose, speed and steering of our car, and two ways to move it on by one step of 0.1 s."""

    def __init__(self, road: Road, s: float, speed: float):
        """Put the car in the middle of our lane."""
        self.road = road
        self.x, self.y, _, self.yaw = (float(v) for v in road.lane_pose(s))
        self.speed = speed
        self.steer = 0.0
        self.s = s
        self.plan = None
        self.slid = False
        self.settle()

    def settle(self):
        """Put the car on the ground and update its position along the road."""
        self.s, self.lateral = self.road.project(self.x, self.y, self.s)
        self.z = self.road.surface_z(self.x, self.y, self.s)
        self.pitch = float(self.road.pitch(self.s))

    @property
    def matrix(self) -> np.ndarray:
        """Pose of the car as a 4x4 matrix from the car frame to the world."""
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        m = np.eye(4)
        m[:3, :3] = [[cy * cp, -sy, cy * sp], [sy * cp, cy, sy * sp], [-sp, 0, cp]]
        m[:3, 3] = self.x, self.y, self.z
        return m

    def follow(self, positions: list):
        """Take over a new plan."""
        m = self.matrix
        self.plan = (np.asarray(positions)[:, :3] @ m[:3, :3].T + m[:3, 3])[:, :2]
        steps = np.diff(np.vstack([[self.x, self.y], self.plan]), axis=0)
        # the points of a plan are 0.1 s apart; its speed is that of its first three steps
        self.plan_speed = float(np.mean((np.linalg.norm(steps, axis=1) / 0.1)[:3]))

    def move_to(self, state: dict, grip: float | None = None):
        """Take over the state that the driver's own controller has computed, as far as the tyres can follow it."""
        self.steer = state.get("steer", self.steer)
        x, y, yaw, speed = state["x"], state["y"], state["yaw"], state["v"]
        turned = _angle(yaw - self.yaw)
        gained = speed - self.speed
        wanted = math.hypot(gained, 0.5 * (self.speed + speed) * turned) / STEP
        self.slid = grip is not None and wanted > grip * GRAVITY
        if self.slid:
            # Brake and turn less, so that the acceleration stays within what the friction allows. The car slides on.
            share = grip * GRAVITY / wanted
            speed = max(0.0, self.speed + share * gained)
            moved = math.hypot(x - self.x, y - self.y) > 1e-4
            course = math.atan2(y - self.y, x - self.x) if moved else self.yaw
            course = self.yaw + share * _angle(course - self.yaw)
            distance = 0.5 * (self.speed + speed) * STEP
            x, y = self.x + distance * math.cos(course), self.y + distance * math.sin(course)
            yaw = self.yaw + share * turned
        self.x, self.y, self.yaw, self.speed = x, y, yaw, speed

    def drive(self, target_speed: float):
        """Drive for 0.1 s with a simple bicycle model, along the plan or our lane if there is none."""
        self.slid = False
        for _ in range(SUBSTEPS):
            look_ahead = max(4.0, 0.9 * self.speed)  # steer at a point 0.9 s ahead, at least 4 m
            if self.plan is not None:
                wanted = self.plan_speed
                far_enough = np.flatnonzero(np.linalg.norm(self.plan - [self.x, self.y], axis=1) >= look_ahead)
                target = self.plan[far_enough[0]] if len(far_enough) else self.plan[-1]
            else:
                wanted = target_speed
                target = [float(v) for v in self.road.lane_pose(self.s + look_ahead)[:2]]
            self._pure_pursuit(target, look_ahead)
            # 2 m/s^2 for each m/s of speed that is missing, within what the car can do
            acceleration = float(np.clip(2.0 * (wanted - self.speed), -MAX_BRAKE, MAX_ACCELERATION))
            self.speed = max(0.0, self.speed + acceleration * SUBSTEP)
            self.x += self.speed * math.cos(self.yaw) * SUBSTEP
            self.y += self.speed * math.sin(self.yaw) * SUBSTEP
            self.yaw += self.speed / WHEELBASE * math.tan(self.steer) * SUBSTEP

    def _pure_pursuit(self, target: tuple[float, float], look_ahead: float):
        """Steer towards a point."""
        angle = _angle(math.atan2(target[1] - self.y, target[0] - self.x) - self.yaw)
        wanted = math.atan2(2 * WHEELBASE * math.sin(angle), look_ahead)
        if self.speed > 0.5:
            self.steer += float(np.clip(wanted - self.steer, -STEER_RATE * SUBSTEP, STEER_RATE * SUBSTEP))
        self.steer = float(np.clip(self.steer, -MAX_STEER, MAX_STEER))


def quaternion(rotation: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a rotation matrix to a quaternion (w, x, y, z)."""
    r = rotation
    w = math.sqrt(max(0.0, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
    return w, x, y, z


def _angle(difference: float) -> float:
    """Bring an angle between -pi and pi."""
    return math.atan2(math.sin(difference), math.cos(difference))
