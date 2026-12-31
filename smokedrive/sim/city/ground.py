"""The ground of the city: streets, kerbs, sidewalks, wear and paint on the road, and the stop signs."""

import math

import numpy as np
from pxr import Usd

from smokedrive.scenes.city_layout import Block, CityLayout, Patch
from smokedrive.scenes.city_streets import CORNER_RADIUS, EDGE, KERB, KERB_HEIGHT, STOP_STREET
from smokedrive.sim.city.materials import Materials
from smokedrive.sim.city.polygons import SQUARE, Polygons
from smokedrive.sim.usd import add_cylinder

KERB_TOP = KERB_HEIGHT + 0.004  # a little higher than the sidewalk
KERB_WIDTH, GUTTER_WIDTH = 0.16, 0.32
SIGN_RADIUS = 0.38 / math.cos(math.pi / 8)  # of the corners of a stop sign


def add_ground(stage: Usd.Stage, layout: CityLayout, materials: Materials):
    """Add everything on the ground."""
    road, gutter, kerb, sidewalk = Polygons(3.0), Polygons(1.5), Polygons(1.5), Polygons(3.0)
    road.add_flat([(-EDGE, -EDGE), (EDGE, -EDGE), (EDGE, EDGE), (-EDGE, EDGE)], -0.004)
    for block in layout.blocks:
        corners = outline(block)
        sidewalk.add_flat(corners, KERB_HEIGHT)
        for a, b in zip(corners, np.roll(corners, -1, axis=0)):
            if (np.abs([a, b]).min(0) >= EDGE - 1e-6).any():
                continue  # no street on this side
            along = (b - a) / max(np.linalg.norm(b - a), 1e-9)
            inwards = np.array([-along[1], along[0]])
            kerb.add_wall(a, b, -0.01, KERB_TOP)
            kerb.add_flat([a, b, b + inwards * KERB_WIDTH, a + inwards * KERB_WIDTH], KERB_TOP)
            outer = a - inwards * GUTTER_WIDTH, b - inwards * GUTTER_WIDTH
            gutter.add([(*outer[0], 0.003), (*outer[1], 0.003), (*b, 0.012), (*a, 0.012)])
    road.create(stage, "/World/Ground/Asphalt", materials.road)
    sidewalk.create(stage, "/World/Ground/Sidewalk", materials.sidewalk)
    kerb.create(stage, "/World/Ground/Kerb", materials.kerb)
    gutter.create(stage, "/World/Ground/Gutter", materials.gutter)
    add_marks(stage, layout, materials)
    for k, side in enumerate((1.0, -1.0)):
        add_stop_sign(stage, f"/World/Signs/Stop{k}", side, materials)


def outline(block: Block) -> np.ndarray:
    """Get the outline of a block, counterclockwise, with round corners where two streets meet."""
    points = []
    for x, y, inwards, start in (
        (block.x1, block.y0, (-1, 1), -90.0),
        (block.x1, block.y1, (-1, -1), 0.0),
        (block.x0, block.y1, (1, -1), 90.0),
        (block.x0, block.y0, (1, 1), 180.0),
    ):
        if max(abs(x), abs(y)) >= EDGE - 1e-6:
            points.append((x, y))
            continue
        cx, cy = x + inwards[0] * CORNER_RADIUS, y + inwards[1] * CORNER_RADIUS
        for angle in np.radians(np.linspace(start, start + 90.0, 7)):
            points.append((cx + CORNER_RADIUS * math.cos(angle), cy + CORNER_RADIUS * math.sin(angle)))
    return np.array(points)


def add_marks(stage: Usd.Stage, layout: CityLayout, materials: Materials):
    """Add repaired asphalt, stains and paint."""
    repairs, stains, paint = Polygons(4.0), Polygons(1.0), Polygons(1.0)
    for patch in layout.repairs:
        repairs.add_patch(patch, 0.002)
    for patch in layout.stains:
        stains.add_patch(patch, 0.004, SQUARE)
    for bar in layout.paint:
        paint.add_patch(bar, 0.006, _paint_image(bar))
    repairs.create(stage, "/World/Ground/Repairs", materials.repair)
    stains.create(stage, "/World/Ground/Stains", materials.stain)
    paint.create(stage, "/World/Ground/Paint", materials.paint)


def _paint_image(bar: Patch) -> list[tuple[float, float]]:
    """Pick the part of the paint image for one bar. The image shows 6 m of paint."""
    end = bar.shift + bar.length / 6.0
    return [(bar.shift, 0), (end, 0), (end, 1), (bar.shift, 1)]


def add_stop_sign(stage: Usd.Stage, path: str, side: float, materials: Materials):
    """Add a stop sign at the right kerb, for cars that go north (side 1) or south (side -1)."""
    x, y = side * (KERB + 0.7), STOP_STREET - side * (KERB + 1.6)
    add_cylinder(stage, f"{path}/Post", 0.03, 2.6, materials.steel, (x, y, KERB_HEIGHT + 1.3))
    corners, st = [], []
    for k in range(8):
        angle = math.pi / 8 + k * math.pi / 4
        right, up = math.cos(angle), math.sin(angle)
        corners.append((x - side * SIGN_RADIUS * right, y - side * 0.035, KERB_HEIGHT + 2.35 + SIGN_RADIUS * up))
        scale = 0.5 / math.cos(math.pi / 8) * (1 - 4 / 512)  # the sign fills the image, except for two pixels
        st.append((0.5 - scale * right, 0.5 + scale * up))
    panel = Polygons()
    panel.add(corners, st)
    panel.create(stage, f"{path}/Panel", materials.stop_sign)
    back = Polygons()  # just behind the face, so that nobody sees a mirrored STOP from the other side
    back.add([(cx, cy + side * 0.003, cz) for cx, cy, cz in corners], st)
    back.create(stage, f"{path}/Back", materials.sign_back)
