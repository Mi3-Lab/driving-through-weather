"""Turns a plan into motion with AlpaSim's own controller: a nonlinear MPC and its vehicle model.

All results in the paper use it. It needs the AlpaSim packages (docs/SETUP.md).
"""

import math
from pathlib import Path

import numpy as np
from alpasim_controller.mpc_controller import ControllerConfig, MPCGains
from alpasim_controller.system import create_system
from alpasim_grpc.v0.common_pb2 import DynamicState, Pose, PoseAtTime, Quat, StateAtTime, Trajectory, Vec3
from alpasim_grpc.v0.controller_pb2 import RunControllerAndVehicleModelRequest
from scipy.spatial.transform import Rotation

from smokedrive.config import STEP
from smokedrive.drivers.policy import Plan, pose_yaw

STEP_US = round(STEP * 1e6)


class MpcController:
    """AlpaSim's controller and car model for one run."""

    def __init__(self, log_file: Path):
        """Remember where to log."""
        self.log_file = str(log_file)
        self.system = None

    def advance(self, poses: list, speed: float, plan: Plan) -> dict:
        """Follow the plan for 0.1 s and return the new state of the car."""
        now = poses[-1]
        timestamp = int(now[0])
        if self.system is None:
            self.system = self._create(poses, speed)
        x, y, z, w = Rotation.from_matrix(plan.rotations).as_quat().T
        targets = zip(plan.positions, np.stack([w, x, y, z], 1))
        reference = [pose_at(timestamp, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))]
        reference += [pose_at(timestamp + (k + 1) * STEP_US, *target) for k, target in enumerate(targets)]

        request = RunControllerAndVehicleModelRequest(
            session_uuid="smokedrive",
            state=_state_at(now, DynamicState(linear_velocity=Vec3(x=speed))),
            planned_trajectory_in_rig=Trajectory(poses=reference),
            future_time_us=timestamp + STEP_US,
            coerce_dynamic_state=False,
            pose_reporting_interval_us=0,
        )
        end = self.system.run_controller_and_vehicle_model(request).states[-1]
        position, rotation = end.pose_local_to_rig.vec, end.pose_local_to_rig.quat
        velocity = end.dynamic_state.linear_velocity
        return {
            "x": position.x,
            "y": position.y,
            "yaw": pose_yaw((timestamp, 0.0, 0.0, 0.0, rotation.w, rotation.x, rotation.y, rotation.z)),
            "v": float(np.hypot(velocity.x, velocity.y)),
            "steer": float(self.system.control_input[0]),
        }

    def _create(self, poses: list, speed: float):
        """Create AlpaSim's controller for a car that is already moving."""
        before, now = poses[-2], poses[-1]
        turned = pose_yaw(now) - pose_yaw(before)
        yaw_rate = math.atan2(math.sin(turned), math.cos(turned)) / ((now[0] - before[0]) / 1e6)
        motion = DynamicState(linear_velocity=Vec3(x=speed), angular_velocity=Vec3(z=yaw_rate))
        config = ControllerConfig(mpc_implementation="nonlinear", n_horizon=20, dt_mpc=STEP, gains=MPCGains())
        return create_system(self.log_file, _state_at(now, motion), config)


def pose_at(timestamp: int, position: tuple, quaternion: tuple) -> PoseAtTime:
    """Put a pose into AlpaSim's format."""
    x, y, z = (float(v) for v in position)
    qw, qx, qy, qz = (float(v) for v in quaternion)
    return PoseAtTime(timestamp_us=timestamp, pose=Pose(vec=Vec3(x=x, y=y, z=z), quat=Quat(w=qw, x=qx, y=qy, z=qz)))


def _state_at(pose: tuple, motion: DynamicState) -> StateAtTime:
    """Put a pose and its motion into AlpaSim's format."""
    timestamp = int(pose[0])
    return StateAtTime(timestamp_us=timestamp, pose=pose_at(timestamp, pose[1:4], pose[4:8]).pose, state=motion)
