"""Small helpers for building USD scenes: materials, meshes and scattered objects."""

import math
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from smokedrive.paths import assets

NVIDIA_ASSETS = "https://omniverse-content-production.s3-us-west-2.amazonaws.com"
FLOAT, FLOAT2, FLOAT4 = Sdf.ValueTypeNames.Float, Sdf.ValueTypeNames.Float2, Sdf.ValueTypeNames.Float4
COLOR, NORMAL = Sdf.ValueTypeNames.Color3f, Sdf.ValueTypeNames.Normal3f


# ---- materials ----


def library_material(stage: Usd.Stage, path: str, name: str, tile: float, **inputs: float) -> UsdShade.Material:
    """Use a material of NVIDIA's base library."""
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.SetSourceAsset(Sdf.AssetPath(f"{NVIDIA_ASSETS}/Materials/Base/Natural/{name}.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier(name, "mdl")
    shader.CreateInput("project_uvw", Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput("world_or_object", Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput("texture_scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(tile, tile))
    for key, value in inputs.items():
        shader.CreateInput(key, FLOAT).Set(value)
    out = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput("mdl").ConnectToSource(out)
    material.CreateDisplacementOutput("mdl").ConnectToSource(out)
    material.CreateVolumeOutput("mdl").ConnectToSource(out)
    return material


def texture_material(stage: Usd.Stage, path: str, image_file: str, brightness: float = 1.0) -> UsdShade.Material:
    """Make a matte material from an image in assets/textures."""
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", FLOAT).Set(0.92)
    coordinates = UsdShade.Shader.Define(stage, path + "/UV")
    coordinates.CreateIdAttr("UsdPrimvarReader_float2")
    coordinates.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    coordinates.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    texture = UsdShade.Shader.Define(stage, path + "/Texture")
    texture.CreateIdAttr("UsdUVTexture")
    file = str(assets() / "textures" / image_file)
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(file))
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(brightness, brightness, brightness, 1.0))
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(coordinates.ConnectableAPI(), "result")
    texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader.CreateInput("diffuseColor", COLOR).ConnectToSource(texture.ConnectableAPI(), "rgb")
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def tiled_image(
    stage: Usd.Stage,
    path: str,
    file: Path,
    coordinates: str,
    colours: str,
    scale: tuple | None = None,
    bias: tuple | None = None,
) -> UsdShade.Shader:
    """Add an image of a UsdPreviewSurface material, which repeats in both directions.

    coordinates   name of the mesh's coordinates to lay it over, such as "st"
    colours       "sRGB" for a picture, "raw" for numbers such as roughness or bumps
    scale, bias   the image's values are multiplied by scale, then bias is added
    """
    reader = UsdShade.Shader.Define(stage, f"{path}_uv")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set(coordinates)
    reader.CreateOutput("result", FLOAT2)
    texture = UsdShade.Shader.Define(stage, path)
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(file)))
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(colours)
    texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    if scale:
        texture.CreateInput("scale", FLOAT4).Set(Gf.Vec4f(*scale))
    if bias:
        texture.CreateInput("bias", FLOAT4).Set(Gf.Vec4f(*bias))
    texture.CreateInput("st", FLOAT2).ConnectToSource(reader.ConnectableAPI(), "result")
    texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    texture.CreateOutput("r", FLOAT)
    return texture


NUMBERS = ("normalmap_texture", "reflectionroughness_texture")  # images that hold numbers, not colours


def pbr_material(stage: Usd.Stage, path: str, raw: tuple[str, ...] = NUMBERS, **inputs) -> UsdShade.Material:
    """Make a material with NVIDIA's OmniPBR shader. Inputs that end in _texture are image files.

    Images of the inputs named in `raw` are read as numbers, not as colours. The city and rain materials pass none, so
    their images are read as for the dataset.
    """
    material = UsdShade.Material.Define(stage, path)
    out = pbr_shader(stage, path + "/Shader", raw, **inputs)
    material.CreateSurfaceOutput("mdl").ConnectToSource(out)
    material.CreateDisplacementOutput("mdl").ConnectToSource(out)
    material.CreateVolumeOutput("mdl").ConnectToSource(out)
    return material


def pbr_shader(stage: Usd.Stage, path: str, raw: tuple[str, ...] = NUMBERS, **inputs) -> UsdShade.Output:
    """Make the shader of such a material and get its output."""
    shader = UsdShade.Shader.Define(stage, path)
    shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    for name, value in inputs.items():
        if isinstance(value, bool):
            shader.CreateInput(name, Sdf.ValueTypeNames.Bool).Set(value)
        elif isinstance(value, int):
            shader.CreateInput(name, Sdf.ValueTypeNames.Int).Set(value)
        elif isinstance(value, (str, Path)):
            image = shader.CreateInput(name, Sdf.ValueTypeNames.Asset)
            image.Set(Sdf.AssetPath(str(value)))
            if name in raw:
                image.GetAttr().SetColorSpace("raw")
        elif isinstance(value, tuple) and len(value) == 3:
            shader.CreateInput(name, COLOR).Set(Gf.Vec3f(*value))
        elif isinstance(value, tuple):
            shader.CreateInput(name, Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*value))
        else:
            shader.CreateInput(name, FLOAT).Set(value)
    return shader.CreateOutput("out", Sdf.ValueTypeNames.Token)


def bind(stage: Usd.Stage, path: str, material: UsdShade.Material):
    """Give an object a material."""
    prim = stage.GetPrimAtPath(path)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.strongerThanDescendants)


def bind_from_above(stage: Usd.Stage, path: str, material: UsdShade.Material, tile: float):
    """Give a mesh an image material and lay the image over it from above."""
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray.FromNumpy((points[:, :2] / tile).astype(np.float32)))
    bind(stage, path, material)


# ---- meshes ----


class Strips:
    """Collects ribbons that follow the road and turns them into one mesh."""

    def __init__(self):
        """Start without any ribbons."""
        self.points, self.indices, self.counts = [], [], []

    def add(self, left_points: np.ndarray, right_points: np.ndarray):
        """Add one ribbon."""
        first = len(self.points)
        for i, (a, b) in enumerate(zip(left_points, right_points)):
            self.points.extend((a, b))
            if i:
                k = first + 2 * (i - 1)
                self.indices.extend((k, k + 2, k + 3, k + 1))
                self.counts.append(4)

    def create(self, stage: Usd.Stage, path: str) -> UsdGeom.Mesh:
        """Make a mesh of all ribbons."""
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(self.points, np.float32)))
        mesh.CreateFaceVertexCountsAttr().Set(self.counts)
        mesh.CreateFaceVertexIndicesAttr().Set(self.indices)
        mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr().Set(True)
        return mesh


def grid_faces(rows: int, columns: int) -> np.ndarray:
    """Connect a grid of points, stored row by row, to quadrilaterals."""
    first = (np.arange(rows - 1)[:, None] * columns + np.arange(columns - 1)[None, :]).ravel()
    return np.stack([first, first + columns, first + columns + 1, first + 1], 1)


def grid_normals(points: np.ndarray) -> np.ndarray:
    """Get the upward normals of a grid of points (rows, columns, 3)."""
    normals = np.cross(np.gradient(points, axis=0), np.gradient(points, axis=1))
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-9)
    return np.where(normals[..., 2:3] < 0, -normals, normals)


def create_mesh(
    stage: Usd.Stage,
    path: str,
    points: np.ndarray,
    faces: np.ndarray,
    material: UsdShade.Material,
    st: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    double_sided: bool = True,
) -> UsdGeom.Mesh:
    """Make a mesh from points and faces, which all have the same number of corners."""
    points, faces = np.asarray(points, np.float32), np.asarray(faces, np.int32)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces), faces.shape[1], np.int32)))
    mesh.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.ravel()))
    mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr().Set(double_sided)
    mesh.CreateExtentAttr().Set([Gf.Vec3f(*points.min(0).tolist()), Gf.Vec3f(*points.max(0).tolist())])
    if normals is not None:
        mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(normals, np.float32)))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    if st is not None:
        coordinates = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
        )
        coordinates.Set(Vt.Vec2fArray.FromNumpy(np.asarray(st, np.float32)))
    bind(stage, path, material)
    return mesh


def add_box(
    stage: Usd.Stage, path: str, size: tuple, material: UsdShade.Material, position: tuple, yaw: float = 0.0
) -> UsdGeom.Cube:
    """Add a box."""
    box = UsdGeom.Cube.Define(stage, path)
    box.CreateSizeAttr(1.0)
    xform = UsdGeom.Xformable(box)
    xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    xform.AddRotateZOp().Set(math.degrees(yaw))
    xform.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    bind(stage, path, material)
    return box


def add_cylinder(
    stage: Usd.Stage, path: str, radius: float, height: float, material: UsdShade.Material, position: tuple
) -> UsdGeom.Cylinder:
    """Add an upright cylinder."""
    cylinder = UsdGeom.Cylinder.Define(stage, path)
    cylinder.CreateRadiusAttr(radius)
    cylinder.CreateHeightAttr(height)
    cylinder.CreateAxisAttr("Z")
    UsdGeom.Xformable(cylinder).AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    bind(stage, path, material)
    return cylinder


def add_boxes(
    stage: Usd.Stage, path: str, material: UsdShade.Material, positions: np.ndarray, sizes: tuple, yaws: np.ndarray
):
    """Add many boxes at once. Sizes can be one size for all or one per box."""
    UsdGeom.Cube.Define(stage, f"{path}/Proto").CreateSizeAttr(1.0)
    copy_shape(stage, path, material, positions, sizes, yaws)


def copy_shape(
    stage: Usd.Stage,
    path: str,
    material: UsdShade.Material,
    positions: np.ndarray,
    sizes: tuple,
    yaws: np.ndarray | float,
):
    """Place many copies of the shape at `path`/Proto, which is 1 m wide, deep and high, and give them a material."""
    n = len(positions)
    scales = np.array(np.broadcast_to(np.asarray(sizes, float), (n, 3)))
    proto = f"{path}/Proto"
    scatter(stage, path, [Sdf.Path(proto)], np.zeros(n), positions, scales, np.broadcast_to(yaws, n))
    bind(stage, proto, material)


# ---- colours of library plants ----


# brightness, desaturation and tint of library plants and rocks, by a word in their shader's name. They are lime green
# in sunlight and far too bright, while the conifers of the Sierra are a dark blue-green.
LIBRARY_TONES = {
    "needle": (0.75, 0.22, (0.82, 0.92, 0.88)),
    "leaf": (0.75, 0.22, (0.85, 0.92, 0.85)),
    "branch": (0.75, 0.22, (0.82, 0.92, 0.88)),
    "grass": (0.70, 0.35, (1.0, 0.95, 0.80)),
    "rock": (0.50, 0.15, (0.92, 0.90, 0.86)),
}
BARK_WORDS = ("bark", "trunk", "wood", "stem")  # a shader with one of these in its name colours bark, not leaves


def shader_name(shader: UsdShade.Shader) -> str:
    """Get the path of a shader and the name of its material in small letters, which tell what it colours."""
    return f"{shader.GetPath()} {shader.GetSourceAssetSubIdentifier('mdl') or ''}".lower()


def tone(shader: UsdShade.Shader, brightness: float, desaturation: float, tint: tuple | None = None):
    """Change how bright and colourful a plant material is."""
    shader.CreateInput("albedo_brightness", FLOAT).Set(brightness)
    shader.CreateInput("albedo_desaturation", FLOAT).Set(desaturation)
    if tint:
        shader.CreateInput("diffuse_tint", COLOR).Set(Gf.Vec3f(*tint))


def tone_library_plants(stage: Usd.Stage, *roots: str):
    """Give the library plants and rocks below the roots their tones from LIBRARY_TONES."""
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Shader" or not str(prim.GetPath()).startswith(roots):
            continue
        shader = UsdShade.Shader(prim)
        name = shader_name(shader)
        key = next((word for word in LIBRARY_TONES if word in name), None)
        if key:
            tone(shader, *LIBRARY_TONES[key])


# ---- scattered objects ----


def reference_models(stage: Usd.Stage, root: str, urls: list[str], heights: list[float]) -> list:
    """Load 3D models and scale them to a given height."""
    paths = []
    for url, height in zip(urls, heights):
        source = Usd.Stage.Open(url)
        if source is None:
            raise FileNotFoundError(f"cannot open {url}")
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        box = bounds.ComputeWorldBound(source.GetPseudoRoot()).ComputeAlignedRange()
        if box.IsEmpty():
            raise ValueError(f"{url} contains no geometry")
        size = box.GetSize()
        z_up = UsdGeom.GetStageUpAxis(source) == UsdGeom.Tokens.z
        model = UsdGeom.Xform.Define(stage, f"{root}/Proto{len(paths)}")
        model.GetPrim().GetReferences().AddReference(url)
        ops = []
        if not z_up:
            ops.append(model.AddRotateXOp())
            ops[-1].Set(90.0)
        ops.append(model.AddScaleOp(precision=UsdGeom.XformOp.PrecisionDouble, opSuffix="norm"))
        ops[-1].Set(Gf.Vec3d(*([height / (size[2] if z_up else size[1])] * 3)))
        model.SetXformOpOrder(ops)
        paths.append(model.GetPath())
    return paths


def scatter(
    stage: Usd.Stage,
    path: str,
    models: list,
    which: np.ndarray,
    positions: np.ndarray,
    scales: np.ndarray,
    yaws: np.ndarray,
    tilts: np.ndarray | None = None,
) -> UsdGeom.PointInstancer:
    """Place many copies of some models. Scales are one number per copy, or three. Tilts are angles about x and y."""
    instancer = UsdGeom.PointInstancer.Define(stage, path)
    instancer.CreatePrototypesRel().SetTargets(models)
    instancer.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(which.astype(np.int32)))
    instancer.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(positions.astype(np.float32)))
    scales = scales if scales.ndim == 2 else np.repeat(scales[:, None], 3, 1)
    instancer.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(scales.astype(np.float32)))
    rotations = [Gf.Quatd(math.cos(a / 2), 0, 0, math.sin(a / 2)) for a in yaws]
    if tilts is not None:
        rotations = [
            turn * Gf.Quatd(math.cos(b / 2), 0, math.sin(b / 2), 0) * Gf.Quatd(math.cos(a / 2), math.sin(a / 2), 0, 0)
            for turn, (a, b) in zip(rotations, tilts)
        ]
    instancer.CreateOrientationsAttr([Gf.Quath(rotation) for rotation in rotations])
    return instancer


def to_gf(matrix: np.ndarray) -> Gf.Matrix4d:
    """Convert a numpy matrix to a USD matrix, which is transposed."""
    return Gf.Matrix4d(np.asarray(matrix).T.tolist())
