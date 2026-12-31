"""The car's cameras in the USD stage, with the lens of each as described in data/rigs."""

import math

import numpy as np
import omni.replicator.core as rep
from pxr import Gf, Sdf, Usd, UsdGeom

from smokedrive.sim.usd import to_gf

# Calibration frame (z forward, y down) to USD camera frame (-z forward, y up)
CALIBRATION_TO_USD = np.diag([1.0, -1.0, -1.0, 1.0])
SKY = 6.0e4  # distance reported for the sky; the largest round number that fits a 16-bit float


class CameraRig:
    """All cameras of the car."""

    def __init__(self, stage: Usd.Stage, rig: dict, names: list[str], width: int, height: int):
        """Add the cameras to the car and set up what they should record."""
        self.width, self.height = width, height
        self.car = UsdGeom.Xform.Define(stage, "/World/Ego")
        self.pose_on_car, self.outputs = {}, {}
        for name in names:
            path = f"/World/Ego/{name}"
            calibration = rig[name]
            add_camera = add_pinhole_camera if calibration.get("model") == "pinhole" else add_ftheta_camera
            camera = add_camera(stage, path, calibration, width, height)
            self.pose_on_car[name] = np.asarray(calibration["T_sensor_rig"])
            UsdGeom.Xformable(camera).MakeMatrixXform().Set(to_gf(self.pose_on_car[name] @ CALIBRATION_TO_USD))
            product = rep.create.render_product(path, (width, height))
            self.outputs[name] = []
            for output in ("rgb", "distance_to_camera"):
                annotator = rep.AnnotatorRegistry.get_annotator(output)
                annotator.attach([product])
                self.outputs[name].append(annotator)

    def move_to(self, car_matrix: np.ndarray):
        """Move the car and its cameras."""
        self.car_matrix = car_matrix
        self.car.MakeMatrixXform().Set(to_gf(car_matrix))

    def image(self, name: str) -> np.ndarray:
        """Get the image of one camera after rendering."""
        rgb, _ = self.outputs[name]
        return np.ascontiguousarray(np.asarray(rgb.get_data())[..., :3])

    def read(self) -> dict:
        """Get the image, the distances and the pose of each camera after rendering."""
        frames = {}
        for name, (_, distance) in self.outputs.items():
            image = self.image(name)
            d = np.asarray(distance.get_data(), np.float32)
            if d.size == 0:
                raise RuntimeError("Isaac Sim rendered nothing, most likely because the GPU is out of memory")
            d = d.reshape(self.height, self.width)
            d = np.where(np.isfinite(d) & (d > 0), np.minimum(d, SKY), SKY).astype(np.float16)
            frames[name] = {"rgb": image, "distance": d, "pose": self.car_matrix @ self.pose_on_car[name]}
        return frames


def add_ftheta_camera(stage: Usd.Stage, path: str, calibration: dict, width: int, height: int) -> Usd.Prim:
    """Add a wide-angle camera, with its lens polynomial fitted again because Isaac Sim takes degree 4 and not 5."""
    camera = UsdGeom.Camera.Define(stage, path)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.1, 20000.0))
    camera.CreateFocalLengthAttr(10.0)
    camera.CreateHorizontalApertureAttr(34.6)
    camera.CreateVerticalApertureAttr(34.6 * height / width)

    polyval, polyfit = np.polynomial.polynomial.polyval, np.polynomial.polynomial.polyfit
    max_angle = calibration["max_angle"]
    r = np.linspace(0, float(polyval(max_angle, calibration["angle_to_pixeldist_poly"])), 400)
    coefficients = polyfit(r, polyval(r, calibration["pixeldist_to_angle_poly"]), 4)

    prim = camera.GetPrim()
    prim.AddAppliedSchema("OmniLensDistortionFthetaAPI")
    prim.CreateAttribute("omni:lensdistortion:model", Sdf.ValueTypeNames.Token).Set("ftheta")

    def set_lens(name: str, value, kind=Sdf.ValueTypeNames.Float):
        """Set one value of the lens."""
        prim.CreateAttribute(f"omni:lensdistortion:ftheta:{name}", kind).Set(value)

    for i, k in enumerate(coefficients):
        set_lens(f"k{i}", float(k))
    set_lens("nominalWidth", float(calibration["resolution"][0]))
    set_lens("nominalHeight", float(calibration["resolution"][1]))
    set_lens("opticalCenter", Gf.Vec2f(*calibration["principal_point"]), Sdf.ValueTypeNames.Float2)
    set_lens("maxFov", float(2 * math.degrees(max_angle)))
    return prim


def add_pinhole_camera(stage: Usd.Stage, path: str, calibration: dict, width: int, height: int) -> Usd.Prim:
    """Add an ordinary camera without distortion."""
    full_width, full_height = calibration["resolution"]
    fx, fy = calibration["fx"] * width / full_width, calibration["fy"] * height / full_height
    cx, cy = calibration["cx"] * width / full_width, calibration["cy"] * height / full_height
    camera = UsdGeom.Camera.Define(stage, path)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.1, 20000.0))
    camera.CreateProjectionAttr(UsdGeom.Tokens.perspective)
    focal_length = 20.0  # the apertures below are relative to it, so its value does not change the picture
    camera.CreateFocalLengthAttr(focal_length)
    camera.CreateHorizontalApertureAttr(width / fx * focal_length)
    camera.CreateVerticalApertureAttr(height / fy * focal_length)
    camera.CreateHorizontalApertureOffsetAttr((width / 2 - cx) / fx * focal_length)
    camera.CreateVerticalApertureOffsetAttr((cy - height / 2) / fy * focal_length)
    return camera.GetPrim()
