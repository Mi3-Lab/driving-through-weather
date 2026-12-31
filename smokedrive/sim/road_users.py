"""The other road users in the USD stage: 3-D models, lamps and poses."""

import json
import math
from collections.abc import Callable

from pxr import Gf, Usd, UsdGeom, UsdLux

from smokedrive.paths import DATA, assets
from smokedrive.scenes.actors import PERSON, ActorState
from smokedrive.scenes.base import Scene
from smokedrive.sim.people import add_person
from smokedrive.sim.simple_car import add_simple_car

PERSON_FOOTPRINT = (0.6, 0.6, 0.0, 0.0)

# colour and brightness of the lamps
LAMPS = {
    "hazard": ((1.0, 0.55, 0.05), 3.0e4),
    "red": ((1.0, 0.05, 0.02), 3.0e4),
    "head": ((1.0, 0.93, 0.80), 1.2e5),
    "tail": ((1.0, 0.04, 0.02), 8.0e3),
    "brake": ((1.0, 0.02, 0.01), 4.0e4),
}


class RoadUsers:
    """All road users of a scene.

    footprints: {role: (length, width, centre x, centre y)} measured on the models, so that the collision check uses
    exactly the shapes that are drawn.
    """

    def __init__(self, stage: Usd.Stage, scene: Scene, update: Callable, lamp_brightness: dict[str, float]):
        """Load all road users of a scene and measure them."""
        self.road = scene.road
        self.lamp_brightness = {name: full * lamp_brightness.get(name, 1.0) for name, (_, full) in LAMPS.items()}
        self.prims, self.lamps, self.footprints = {}, {}, {}
        actors = scene.actors(0.0)
        for actor in actors:
            self.prims[actor.role] = self._load(stage, actor, update)
        for _ in range(10):
            update()
        for actor in actors:
            if actor.model == PERSON:
                self.footprints[actor.role] = PERSON_FOOTPRINT
                self.lamps[actor.role] = []
                continue
            length, width, cx, cy, height = stand_on_ground(stage, f"/World/Actors/{actor.role}", actor.model)
            self.footprints[actor.role] = (length, width, cx, cy)
            self.lamps[actor.role] = self._add_lamps(stage, actor, length, width, cx, cy, height)

    def _load(self, stage: Usd.Stage, actor: ActorState, update: Callable) -> UsdGeom.Xform:
        """Load the 3D model of one road user."""
        path = f"/World/Actors/{actor.role}"
        prim = UsdGeom.Xform.Define(stage, path)
        if actor.model == PERSON:
            add_person(stage, f"{path}/Body", update)
        else:
            load_vehicle(stage, path, actor.model)
        return prim

    def _add_lamps(
        self, stage: Usd.Stage, actor: ActorState, length: float, width: float, cx: float, cy: float, height: float
    ) -> list:
        """Add the lamps of a vehicle, switched off."""
        front, rear = cx + length / 2 - 0.05, cx - length / 2 + 0.05
        left, right = cy + width / 2, cy - width / 2
        positions = {
            "hazard": [
                (rear, left - 0.2, 0.9),
                (rear, right + 0.2, 0.9),
                (front, left - 0.2, 0.75),
                (front, right + 0.2, 0.75),
            ],
            "red": [(cx + length / 4, left - 0.3, height - 0.2), (cx + length / 4, right + 0.3, height - 0.2)],
            "head": [(front, left - 0.35, 0.7), (front, right + 0.35, 0.7)],
            "tail": [(rear, left - 0.3, 0.95), (rear, right + 0.3, 0.95)],
            "brake": [(rear, left - 0.3, 0.95), (rear, right + 0.3, 0.95)],
        }
        lamps = []
        for name, (colour, _) in LAMPS.items():
            for k, position in enumerate(positions[name] if name in actor.lights else []):
                lamp = UsdLux.SphereLight.Define(stage, f"/World/Actors/{actor.role}/{name}{k}")
                lamp.CreateRadiusAttr(0.08)
                lamp.CreateColorAttr(Gf.Vec3f(*colour))
                lamp.CreateIntensityAttr(0.0)
                xform = UsdGeom.Xformable(lamp)
                xform.AddTranslateOp().Set(Gf.Vec3d(*position))
                if name == "head":  # a beam onto the road, 5 degrees down; lights shine along their -z axis
                    xform.AddRotateYOp().Set(-85.0)
                    beam = UsdLux.ShapingAPI.Apply(lamp.GetPrim())
                    beam.CreateShapingConeAngleAttr(32.0)
                    beam.CreateShapingConeSoftnessAttr(0.4)
                lamps.append((name, lamp))
        return lamps

    def update(self, actors: list[ActorState]):
        """Move everyone to where they are now and switch their lamps."""
        for actor in actors:
            pitch = 0.0
            if actor.model != PERSON:
                pitch = float(self.road.pitch(actor.s, half_length=1.0))
                if math.cos(actor.yaw - float(self.road.centre_line(actor.s)[3])) < 0:
                    pitch = -pitch  # facing the other way, uphill becomes downhill
            tilt, turn = (
                Gf.Rotation(Gf.Vec3d(0, 1, 0), math.degrees(pitch)),
                Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(actor.yaw)),
            )
            pose = Gf.Matrix4d(1).SetRotate(tilt * turn)
            pose.SetTranslateOnly(Gf.Vec3d(actor.x, actor.y, actor.z))
            self.prims[actor.role].MakeMatrixXform().Set(pose)
            for name, lamp in self.lamps[actor.role]:
                lamp.GetIntensityAttr().Set(self.lamp_brightness[name] if actor.lights.get(name) else 0.0)


def load_vehicle(stage: Usd.Stage, path: str, model: str):
    """Load the 3D model of a vehicle."""
    entry = vehicle(model)
    if "paint" in entry:
        return add_simple_car(stage, f"{path}/Body", tuple(entry["paint"]), entry.get("pilot", False))
    body = UsdGeom.Xform.Define(stage, f"{path}/Body")
    body.GetPrim().GetReferences().AddReference(str(assets() / "vehicles" / entry["file"]))


def stand_on_ground(stage: Usd.Stage, path: str, model: str) -> tuple[float, float, float, float, float]:
    """Turn, centre and lower a vehicle so that it stands on the ground at the origin, and measure it."""
    parent, body = stage.GetPrimAtPath(path), stage.GetPrimAtPath(f"{path}/Body")
    xform = UsdGeom.Xformable(body)

    def move(name: str, offset: Gf.Vec3d):
        """Shift the model."""
        xform.AddTranslateOp(opSuffix=name).Set(offset)
        ops = xform.GetOrderedXformOps()
        xform.SetXformOpOrder([ops[-1], *ops[:-1]])  # moves happen after the model's own rotation and scale

    low, high = _extent(parent, body)
    if high[1] - low[1] > high[0] - low[0]:
        xform.AddRotateZOp(opSuffix="along").Set(90.0)
    if vehicle(model).get("drives_backwards"):
        xform.AddRotateZOp(opSuffix="front").Set(180.0)
    low, high = _extent(parent, body)
    cx, cy = (low[0] + high[0]) / 2, (low[1] + high[1]) / 2
    if abs(cx) > 0.05 or abs(cy) > 0.05:
        move("center", Gf.Vec3d(-cx, -cy, 0.0))
    if abs(low[2]) > 0.05:
        move("ground", Gf.Vec3d(0.0, 0.0, -low[2]))
    low, high = _extent(parent, body)
    size = high - low
    return size[0], size[1], (low[0] + high[0]) / 2, (low[1] + high[1]) / 2, size[2]


def vehicle(name: str) -> dict:
    """Look up a vehicle in data/vehicles.json."""
    return _VEHICLES[name]


_VEHICLES = json.loads((DATA / "vehicles.json").read_text())


def _extent(parent: Usd.Prim, body: Usd.Prim) -> tuple[Gf.Vec3d, Gf.Vec3d]:
    """Get the lowest and highest corner of a model's bounding box."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], useExtentsHint=False)
    bounds = cache.ComputeRelativeBound(body, parent).ComputeAlignedRange()
    return bounds.GetMin(), bounds.GetMax()
