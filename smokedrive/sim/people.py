"""The people who stand beside the road or cross it. The library character comes with its arms stretched out sideways,
which looks like someone directing traffic, so the arms are lowered by editing the skeleton's rest pose."""

import math
import re
from collections.abc import Callable

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdSkel, Vt

from smokedrive.sim.usd import NVIDIA_ASSETS

CHARACTER = (
    f"{NVIDIA_ASSETS}/Assets/Isaac/6.2/Isaac/People/Characters/"
    "original_male_adult_construction_01/male_adult_construction_01.usd"
)
ARM_ANGLE = math.radians(12.0)  # between the lowered arm and the vertical


def add_person(stage: Usd.Stage, path: str, update: Callable):
    """Add a person and lower their arms."""
    body = UsdGeom.Xform.Define(stage, path)
    body.GetPrim().GetReferences().AddReference(CHARACTER)
    for _ in range(5):  # the character has to be loaded before its skeleton can be edited
        update()
    for prim in Usd.PrimRange(body.GetPrim()):
        if prim.IsA(UsdSkel.Skeleton):
            lower_arms(UsdSkel.Skeleton(prim))


def lower_arms(skeleton: UsdSkel.Skeleton):
    """Turn the upper arms down until they hang almost straight."""
    names = [str(joint).rsplit("/", 1)[-1] for joint in skeleton.GetJointsAttr().Get()]
    parents = list(UsdSkel.Topology(skeleton.GetJointsAttr().Get()).GetParentIndices())
    local = [Gf.Matrix4d(m) for m in skeleton.GetRestTransformsAttr().Get()]

    def find(pattern: str) -> int | None:
        """Find the first joint whose name matches the pattern."""
        return next((i for i, name in enumerate(names) if re.search(pattern, name, re.IGNORECASE)), None)

    def position(joint: int) -> np.ndarray:
        """Get the position of a joint."""
        return np.array(pose[joint].ExtractTranslation())

    pose = _pose_of_joints(local, parents)
    up = position(find("head$")) - position(find("hip|pelvis"))
    up /= np.linalg.norm(up)
    for side in ("L", "R"):
        upper_arm = find(rf"(^|_){side}_?upper_?arm$")
        forearm = parents.index(upper_arm)
        arm = position(forearm) - position(upper_arm)
        outward = arm - np.dot(arm, up) * up
        outward /= np.linalg.norm(outward) + 1e-9
        wanted = -up * math.cos(ARM_ANGLE) + outward * math.sin(ARM_ANGLE)

        shoulder = Gf.Vec3d(*position(upper_arm))
        turn = Gf.Matrix4d().SetRotate(_rotation_between(arm, wanted))
        turn = Gf.Matrix4d().SetTranslate(-shoulder) * turn * Gf.Matrix4d().SetTranslate(shoulder)
        local[upper_arm] = pose[upper_arm] * turn * pose[parents[upper_arm]].GetInverse()
        pose = _pose_of_joints(local, parents)
    skeleton.GetRestTransformsAttr().Set(Vt.Matrix4dArray(local))


def _pose_of_joints(local: list, parents: list) -> list:
    """Work out where each joint is relative to the character."""
    pose = []
    for matrix, parent in zip(local, parents):
        pose.append(matrix if parent < 0 else matrix * pose[parent])
    return pose


def _rotation_between(a: np.ndarray, b: np.ndarray) -> Gf.Rotation:
    """Find the rotation that turns one vector into another."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    axis = np.cross(a, b)
    sine = np.linalg.norm(axis)
    if sine < 1e-8:
        return Gf.Rotation(Gf.Vec3d(1, 0, 0), 0.0)
    return Gf.Rotation(Gf.Vec3d(*(axis / sine)), math.degrees(math.atan2(sine, float(np.dot(a, b)))))
