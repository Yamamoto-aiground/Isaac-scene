# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Place the library room around the fixed dual-arm book cart and stock the working shelf row.

The robot USD is fixed to the world at its root, so the robot stays at the origin and the S1 library
furniture is rotated and translated into the robot frame instead. The working shelf faces the arms (+Y).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

ROOM_Z_SHIFT = 0.04
"""The S1 floor top is at z = -0.04; the robot floor is at z = 0."""


@dataclass(frozen=True)
class ShelfLayout:
    """Working shelf position and the stocked row, in the robot frame [m]."""

    front_y: float = -0.60
    """Front edge of the working shelf board."""
    center_x: float = 0.05
    """Shelf centre along the row."""
    board_z: float = 0.86 + ROOM_Z_SHIFT
    """Top surface of the working board (S1 shelf A)."""
    spine_inset: float = 0.02
    """Distance of the row's spines behind the board front."""
    slot_x: float = 0.05
    """Centre of the empty slot the book goes into (just to armA's side of the gap between the shoulders)."""
    slot_width: float = 0.064
    """Clear width of the empty slot."""
    neighbor_depth: float = 0.16
    """Depth of the stocked books (S1 book size)."""
    max_neighbor_height: float = 0.205
    """Row books stay below the gripper flange while the book is inserted."""
    book_gap: float = 0.003
    """Gap between neighbouring books of the row."""
    back_stop: bool = False
    """Put a back board right behind the row, so a row pushed sideways at its spines slides instead of turning."""

    @property
    def spine_y(self) -> float:
        return self.front_y - self.spine_inset

    def metadata(self):
        return asdict(self) | {"spine_y": self.spine_y}


def s1_to_robot(layout: ShelfLayout):
    """Return a function mapping an S1 point to the robot frame (shelf A becomes the working shelf)."""
    tx, ty = layout.center_x, layout.front_y + 1.16

    def transform(xyz):
        x, y, z = xyz
        return (y + tx, -x + ty, z + ROOM_Z_SHIFT)

    return transform


def row_books(layout: ShelfLayout, count_each_side: int = 9):
    """Return (name, size, centre, colour index) of the stocked row on both sides of the slot."""
    widths = (0.030, 0.034, 0.036, 0.031, 0.033)
    heights = (0.195, 0.180, 0.205, 0.185, 0.200, 0.190)
    gap = layout.book_gap
    books = []
    for side in (-1, 1):
        edge = layout.slot_x + side * layout.slot_width / 2
        for i in range(count_each_side):
            w = widths[(i + (side > 0)) % len(widths)]
            h = heights[(i * 2 + (side > 0)) % len(heights)]
            centre_x = edge + side * w / 2
            edge = centre_x + side * (w / 2 + gap)
            books.append((
                f"Row{'L' if side < 0 else 'R'}{i}",
                (w, layout.neighbor_depth, h),
                (centre_x, layout.spine_y - layout.neighbor_depth / 2, layout.board_z + h / 2),
                i + (side > 0),
            ))
    return books


WOOD = (0.38, 0.24, 0.13)
BOOK_COLORS = [(0.13, 0.31, 0.51), (0.45, 0.20, 0.17), (0.27, 0.43, 0.24), (0.45, 0.29, 0.48)]


def room_boxes(layout: ShelfLayout):
    """Return the static room furniture as (name, size, centre, color, collision) in the robot frame [m].

    This is the room shell, the two S1 bookcases (A is the working shelf) and the S1 library atmosphere,
    as in s1_library_scene, without the stocked row of the working shelf, plus the working row's back board
    when ``layout.back_stop`` is set. It has no Isaac Sim dependency so
    the planner's clearance checks can use it too.

    Returns:
        List of boxes and the atmosphere inventory returned by ``add_library_atmosphere``.
    """
    from isaaclab_arena_examples.library.s1.s1_library_room import add_library_atmosphere

    to_robot = s1_to_robot(layout)
    boxes = []

    def s1_box(name, size, xyz, color, collision=True, parent=None, mass=None):
        """S1 room cuboid factory (S1 frame); a 90 degree turn swaps the footprint axes."""
        if parent is not None:  # child of a moving S1 book; not used here
            return
        boxes.append((name, (size[1], size[0], size[2]), to_robot(xyz), color, collision))

    s1_box("Floor", (5.8, 7.2, 0.10), (0.0, -0.30, -0.09), (0.55, 0.48, 0.38))
    s1_box("RearWall", (0.08, 7.2, 2.6), (2.1, -0.3, 1.3), (0.82, 0.84, 0.79))
    s1_box("SideWall", (3.3, 0.08, 2.6), (0.45, 3.25, 1.3), (0.78, 0.82, 0.83))
    for letter, cy, surface in (("A", 0.0, 0.86), ("B", 1.80, 1.52)):
        s1_box(f"Shelf{letter}Board", (0.40, 1.0, 0.035), (1.36, cy, surface - 0.0175), WOOD)
        s1_box(f"Shelf{letter}Back", (0.025, 1.0, 2.14), (1.56, cy, 1.03), WOOD)
        for side in (-1, 1):
            s1_box(f"Shelf{letter}Side{side + 1}", (0.4, 0.025, 2.14), (1.36, cy + side * 0.5, 1.03), WOOD)
        s1_box(f"Shelf{letter}UpperBoard", (0.4, 1.0, 0.03), (1.36, cy, 1.62 if letter == "A" else 0.72), WOOD)
        s1_box(f"Shelf{letter}Top", (0.4, 1.0, 0.03), (1.36, cy, 2.1), WOOD)
        for i in range(18):
            s1_box(
                f"Shelf{letter}UpperBook{i}",
                (0.16, 0.035, 0.24),
                (1.35, cy - 0.425 + i * 0.05, 1.755 if letter == "A" else 0.855),
                BOOK_COLORS[i % 4],
            )
    room = add_library_atmosphere(s1_box)
    if layout.back_stop:
        thickness, height = 0.02, 0.30
        back = layout.spine_y - layout.neighbor_depth - 0.001
        boxes.append((
            "ShelfABackStop",
            (1.0 - 0.05, thickness, height),
            (layout.center_x, back - thickness / 2, layout.board_z + height / 2),
            WOOD,
            True,
        ))
    return boxes, room


def create_shelving_room(
    sim_utils,
    layout: ShelfLayout,
    dynamic_neighbors: int | tuple[int, int] = 2,
    root="/World/Library",
    extra_boxes=(),
):
    """Spawn the library room, the working shelf and its row.

    Args:
        sim_utils: ``isaaclab.sim`` module.
        layout: Working shelf layout.
        dynamic_neighbors: Number of row books on each side of the slot that are dynamic rigid bodies, or a
            (left, right) pair of such numbers.
        root: Parent prim of the static furniture.
        extra_boxes: More static (name, size, centre, color, collision) boxes, such as the reception counter.

    Returns:
        Mapping of dynamic neighbour name to its RigidObjectCfg, and scene metadata.
    """
    from isaaclab.assets import RigidObjectCfg

    friction = sim_utils.RigidBodyMaterialCfg(static_friction=0.5, dynamic_friction=0.4, restitution=0.0)
    counts = {"static_boxes": 0}

    def cuboid(size, color, collision=True, mass=None):
        return sim_utils.CuboidCfg(
            size=size,
            collision_props=(
                sim_utils.CollisionPropertiesCfg(contact_offset=0.001, rest_offset=0.0) if collision else None
            ),
            rigid_props=(
                sim_utils.RigidBodyPropertiesCfg(solver_position_iteration_count=32, solver_velocity_iteration_count=8)
                if mass
                else None
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=mass) if mass else None,
            physics_material=friction if collision else None,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.75),
        )

    def box(name, size, xyz, color, collision=True):
        cfg = cuboid(size, color, collision)
        cfg.func(f"{root}/{name}", cfg, translation=xyz)
        counts["static_boxes"] += 1

    boxes, room = room_boxes(layout)
    for name, size, xyz, color, collision in [*boxes, *extra_boxes]:
        box(name, size, xyz, color, collision)

    neighbors = {}
    counts_lr = dynamic_neighbors if isinstance(dynamic_neighbors, tuple) else (dynamic_neighbors,) * 2
    near = set()
    for side, count in zip("LR", counts_lr):
        near |= {f"Row{side}{i}" for i in range(count)}
    for name, size, centre, ci in row_books(layout):
        color = BOOK_COLORS[ci % 4]
        if name in near:
            neighbors[name] = RigidObjectCfg(
                prim_path=f"/World/{name}",
                spawn=cuboid(size, color, mass=0.18 * size[0] / 0.035),
                init_state=RigidObjectCfg.InitialStateCfg(pos=centre),
            )
        else:
            box(name, size, centre, color)
    return neighbors, {
        "layout": layout.metadata(),
        "room": room,
        "static_boxes": counts["static_boxes"],
        "dynamic_neighbors": sorted(neighbors),
        "row_books": [dict(name=n, size=s, centre=c) for n, s, c, _ in row_books(layout)],
    }
