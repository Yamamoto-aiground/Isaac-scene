# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The S1 library room with a working bookcase whose width and shelf heights are parameters.

World frame: the S1 room frame raised so the floor top is at z = 0. The working bookcase replaces S1 shelf A;
its front face is the plane x = ``SHELF_FRONT_X`` and it opens towards -X, into the aisle. The rest of the room
(walls, shelf B, the ambient bookcases, the reading corner, and the bookcases added to make it look like a library,
``LIBRARY_STACKS``) is the same for every bookcase size; furniture that a wide bookcase would overlap is left out. The robot works with its arms towards the bookcase (yaw = pi), so
the robot frame's -X is the world +X. Nothing here needs Isaac Sim.
"""

from __future__ import annotations

import json
import numpy as np
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

ROOM_Z_SHIFT = 0.04
"""The S1 floor top is at z = -0.04; this frame puts it at z = 0."""
SHELF_FRONT_X = 1.16
"""World x of the working bookcase's front face (S1 shelf A) [m]."""
WORK_YAW = np.pi
"""Robot yaw while working at the bookcase (arms towards +X)."""

WOOD = (0.38, 0.24, 0.13)
BOOK_COLORS = [(0.13, 0.31, 0.51), (0.45, 0.20, 0.17), (0.27, 0.43, 0.24), (0.45, 0.29, 0.48), (0.55, 0.50, 0.37)]


@dataclass(frozen=True)
class ShelfSpec:
    """Working bookcase and its books; every length in metres."""

    width: float = 1.0
    """Inner width between the side panels."""
    levels: tuple[float, ...] = (0.24, 0.57, 0.90, 1.28, 1.66)
    """Heights of the board top surfaces above the floor, bottom first."""
    depth: float = 0.40
    """Board depth from the front face to the back panel."""
    board: float = 0.03
    """Board thickness."""
    height: float = 2.14
    """Bookcase height (side panels and back)."""
    center_y: float = 0.0
    """World y of the bookcase centre."""
    standoff: float = 0.50
    """Robot origin to the bookcase front face while working (the robot's front wheels are 0.35 m ahead of it)."""
    book_depth: float = 0.18
    """Depth of the stocked books (front to back)."""
    book_heights: tuple[float, ...] = (0.21, 0.23, 0.20, 0.24, 0.22)
    """Heights of the stocked books, cycled along each row."""
    book_widths: tuple[float, ...] = (0.030, 0.034, 0.028, 0.036, 0.032)
    """Thicknesses of the stocked books, cycled along each row."""
    spine_inset: float = 0.02
    """Spines stand this far behind the front face."""
    book_gap: float = 0.002
    """Gap between neighbouring books in a stocked row."""

    def __post_init__(self):
        assert self.width > 0.1 and self.depth > self.book_depth + self.spine_inset, "bookcase too small"
        lv = list(self.levels)
        assert lv == sorted(lv) and lv[0] >= self.board, "levels must rise from the floor"
        assert all(
            b - a > max(self.book_heights) + self.board for a, b in zip(lv, lv[1:])
        ), "the books must fit between the boards"
        assert lv[-1] + max(self.book_heights) < self.height, "the top row must fit under the top"

    @property
    def front_x(self) -> float:
        return SHELF_FRONT_X

    @property
    def spine_x(self) -> float:
        """World x of the stocked books' spines."""
        return SHELF_FRONT_X + self.spine_inset

    @property
    def span(self) -> tuple[float, float]:
        """World y of the inner faces of the two side panels."""
        return self.center_y - self.width / 2, self.center_y + self.width / 2

    def clear_height(self, level: int) -> float:
        """Free height above board ``level`` (to the next board, or to the top)."""
        top = self.levels[level + 1] - self.board if level + 1 < len(self.levels) else self.height - self.board
        return top - self.levels[level]

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> ShelfSpec:
        names = {f.name for f in fields(cls)}
        unknown = set(data) - names
        assert not unknown, f"unknown bookcase keys: {sorted(unknown)}"
        data = {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}
        return cls(**data)


def add_shelf_args(parser):
    """Add the bookcase options (--shelf JSON and per-field overrides) to an argparse parser."""
    group = parser.add_argument_group("bookcase (ShelfSpec)")
    group.add_argument("--shelf", type=Path, default=None, help="JSON file with ShelfSpec fields.")
    group.add_argument("--shelf-width", type=float, default=None, help="Inner width [m].")
    group.add_argument(
        "--shelf-levels", type=str, default=None, help="Board top heights [m], comma separated (e.g. 0.3,0.7,1.1)."
    )
    group.add_argument("--shelf-depth", type=float, default=None, help="Board depth [m].")
    group.add_argument("--shelf-standoff", type=float, default=None, help="Robot origin to the front face [m].")
    group.add_argument("--shelf-center-y", type=float, default=None, help="World y of the bookcase centre [m].")
    return group


def shelf_from_args(args) -> ShelfSpec:
    """Return the ShelfSpec of ``add_shelf_args`` options (JSON first, then the per-field overrides)."""
    data = json.loads(Path(args.shelf).read_text()) if args.shelf else {}
    for key, value in (
        ("width", args.shelf_width),
        ("depth", args.shelf_depth),
        ("standoff", args.shelf_standoff),
        ("center_y", args.shelf_center_y),
    ):
        if value is not None:
            data[key] = value
    if args.shelf_levels:
        data["levels"] = [float(v) for v in args.shelf_levels.split(",")]
    return ShelfSpec.from_json(data)


Box = tuple[str, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], bool]
"""(name, size, centre, colour, collision), world frame [m]."""


def shelf_boxes(spec: ShelfSpec) -> list[Box]:
    """Return the working bookcase (boards, sides, back and top) as static boxes."""
    x0, (y0, y1) = SHELF_FRONT_X, spec.span
    cx, cy = x0 + spec.depth / 2, spec.center_y
    side = 0.025
    out = [
        (
            "WorkBack",
            (0.025, spec.width + 2 * side, spec.height),
            (x0 + spec.depth + 0.0125, cy, spec.height / 2),
            WOOD,
            True,
        ),
        ("WorkTop", (spec.depth, spec.width, spec.board), (cx, cy, spec.height - spec.board / 2), WOOD, True),
    ]
    for k, y in enumerate((y0 - side / 2, y1 + side / 2)):
        out.append((f"WorkSide{k}", (spec.depth, side, spec.height), (cx, y, spec.height / 2), WOOD, True))
    for i, top in enumerate(spec.levels):
        out.append((f"WorkBoard{i}", (spec.depth, spec.width, spec.board), (cx, cy, top - spec.board / 2), WOOD, True))
    return out


@dataclass(frozen=True)
class Book:
    """One book standing on a board with its spine towards the aisle."""

    name: str
    level: int
    size: tuple[float, float, float]
    """(depth along x, thickness along y, height) [m]."""
    center: tuple[float, float, float]
    """World centre [m]."""
    color: tuple[float, float, float] = BOOK_COLORS[0]


def stocked_row(
    spec: ShelfSpec,
    level: int,
    gaps: dict[float, float] = None,
    fill: float = 1.0,
    start: int = 0,
    max_height: float | None = None,
):
    """Return the books of one level from the left panel to the right, leaving empty slots.

    The books before a slot stand right up to it, so a slot has exactly its given width; the space left over by
    the book sizes is at the start of their run (at the left panel, or right after the previous slot).

    Args:
        spec: Bookcase.
        level: Board index.
        gaps: {world y of a slot centre: clear slot width}; books are left out there.
        fill: Fraction of the board width that is stocked, from the left panel.
        start: Offset into the size cycles (so rows differ).
        max_height: Height cap of the books [m].

    Returns:
        Books ordered by y.
    """
    gaps = dict(gaps or {})
    y0, y1 = spec.span
    end = y0 + fill * spec.width
    y, k, out = y0 + 0.004, start, []
    run = 0  # index of the first book since the left panel or the last slot
    while True:
        w = spec.book_widths[k % len(spec.book_widths)]
        h = spec.book_heights[(2 * k + level) % len(spec.book_heights)]
        if max_height is not None:
            h = min(h, max_height - 0.008 * (k % 3))
        for centre, width in sorted(gaps.items()):
            if y + w > centre - width / 2 and y < centre + width / 2:
                if len(out) > run:
                    last = out[-1]
                    slack = centre - width / 2 - (last.center[1] + last.size[1] / 2)
                    out[run:] = [replace(b, center=(b.center[0], b.center[1] + slack, b.center[2])) for b in out[run:]]
                run = len(out)
                y = centre + width / 2
                gaps.pop(centre)
        if y + w > min(end, y1 - 0.004):
            break
        out.append(
            Book(
                f"L{level}B{len(out)}",
                level,
                (spec.book_depth, w, h),
                (spec.spine_x + spec.book_depth / 2, y + w / 2, spec.levels[level] + h / 2),
                BOOK_COLORS[(k + level) % len(BOOK_COLORS)],
            )
        )
        y += w + spec.book_gap
        k += 1
    return out


def row_around(
    spec: ShelfSpec,
    level: int,
    target_y: float,
    target: tuple[float, float, float],
    gaps: tuple[float, float] = (0.002, 0.002),
    neighbor_height: float | None = None,
    name: str = "Target",
) -> list[Book]:
    """Return a stocked row of one level built outwards from a target book standing at ``target_y``.

    Args:
        spec: Bookcase.
        level: Board index.
        target_y: World y of the target book's centre [m].
        target: Target (depth, thickness, height) [m].
        gaps: Clear gaps on the target's -y and +y side [m]; the rest of the row is packed with ``spec.book_gap``.
        neighbor_height: Height cap of the other books (default: the spec's heights) [m].
        name: Name of the target book.

    Returns:
        Books ordered by y; the target is named ``name``, the others ``L<level>N<k>`` / ``L<level>P<k>``
        counted outwards on the -y / +y side.
    """
    y0, y1 = spec.span
    board = spec.levels[level]
    books = [
        Book(
            name,
            level,
            tuple(target),
            (spec.spine_x + target[0] / 2, target_y, board + target[2] / 2),
            (0.80, 0.62, 0.18),
        )
    ]
    for side, gap, tag in ((-1, gaps[0], "N"), (1, gaps[1], "P")):
        edge = target_y + side * (target[1] / 2 + gap)
        k = 0
        while True:
            w = spec.book_widths[(k + (side > 0)) % len(spec.book_widths)]
            h = spec.book_heights[(2 * k + level + (side > 0)) % len(spec.book_heights)]
            if neighbor_height is not None:
                h = min(h, neighbor_height - 0.01 * (k % 2))
            if (side < 0 and edge - w < y0 + 0.004) or (side > 0 and edge + w > y1 - 0.004):
                break
            centre = edge + side * w / 2
            books.append(
                Book(
                    f"L{level}{tag}{k}",
                    level,
                    (spec.book_depth, w, h),
                    (spec.spine_x + spec.book_depth / 2, centre, board + h / 2),
                    BOOK_COLORS[(k + level + (side > 0)) % len(BOOK_COLORS)],
                )
            )
            edge = centre + side * (w / 2 + spec.book_gap)
            k += 1
    return sorted(books, key=lambda b: b.center[1])


def _s1_shell_and_atmosphere():
    """Return the S1 room boxes (world frame) without shelf A: walls, floor, shelf B and the atmosphere."""
    from isaaclab_arena_examples.library.s1.s1_library_room import add_library_atmosphere

    boxes: list[Box] = []

    def s1_box(name, size, xyz, color, collision=True, parent=None, mass=None):
        if parent is None:
            boxes.append((name, tuple(size), (xyz[0], xyz[1], xyz[2] + ROOM_Z_SHIFT), color, collision))

    s1_box("Floor", (5.8, 7.2, 0.10), (0.0, -0.30, -0.09), (0.55, 0.48, 0.38))
    s1_box("RearWall", (0.08, 7.2, 2.6), (2.1, -0.3, 1.3), (0.82, 0.84, 0.79))
    s1_box("SideWall", (3.3, 0.08, 2.6), (0.45, 3.25, 1.3), (0.78, 0.82, 0.83))
    for letter, cy, surface in (("B", 1.80, 1.52),):
        s1_box(f"Shelf{letter}Board", (0.40, 1.0, 0.035), (1.36, cy, surface - 0.0175), WOOD)
        s1_box(f"Shelf{letter}Back", (0.025, 1.0, 2.14), (1.56, cy, 1.03), WOOD)
        for side in (-1, 1):
            s1_box(f"Shelf{letter}Side{side + 1}", (0.4, 0.025, 2.14), (1.36, cy + side * 0.5, 1.03), WOOD)
        s1_box(f"Shelf{letter}UpperBoard", (0.4, 1.0, 0.03), (1.36, cy, 0.72), WOOD)
        s1_box(f"Shelf{letter}Top", (0.4, 1.0, 0.03), (1.36, cy, 2.1), WOOD)
        for i in range(18):
            s1_box(
                f"Shelf{letter}UpperBook{i}",
                (0.16, 0.035, 0.24),
                (1.35, cy - 0.425 + i * 0.05, 0.855),
                BOOK_COLORS[i % 4],
            )
    add_library_atmosphere(s1_box)
    return [b for b in boxes if not b[0].startswith("ShelfA")]


@dataclass(frozen=True)
class Stack:
    """A stocked bookcase of the room's furniture (static, its books do not collide)."""

    name: str
    front_x: float
    """World x of the front face [m]."""
    center_y: float
    width: float
    """Inner width [m]."""
    facing: int
    """-1 opens towards -X (like the working bookcase), +1 towards +X."""
    levels: tuple[float, ...] = (0.24, 0.57, 0.90, 1.28, 1.66)
    height: float = 2.14
    depth: float = 0.32


LIBRARY_STACKS = (
    # along the rear wall, beside the working bookcase (between S1's shelves)
    Stack("RowC", SHELF_FRONT_X, -1.10, 0.90, -1),
    Stack("RowD", SHELF_FRONT_X, -1.95, 0.55, -1),
    Stack("RowE", SHELF_FRONT_X, 0.90, 0.60, -1),
    # free-standing double-sided stacks, lower, clear of the robot's route
    Stack("IslandNorthA", 0.10, 1.75, 1.00, -1, (0.10, 0.44, 0.78, 1.12), 1.45, 0.30),
    Stack("IslandNorthB", 0.76, 1.75, 1.00, 1, (0.10, 0.44, 0.78, 1.12), 1.45, 0.30),
    Stack("IslandSouthA", 0.10, -3.15, 0.90, -1, (0.10, 0.44, 0.78, 1.12), 1.45, 0.30),
    Stack("IslandSouthB", 0.76, -3.15, 0.90, 1, (0.10, 0.44, 0.78, 1.12), 1.45, 0.30),
)
"""Bookcases added to the S1 room so that it looks like a library (the robot's route keeps clear of them)."""


def stack_boxes(stack: Stack) -> list[Box]:
    """Return a stocked bookcase as boxes: colliding panels and boards, and books (no collision)."""
    f, d, n = stack.front_x, stack.depth, stack.facing
    cx = f - n * d / 2
    side, back = 0.025, 0.02
    y0, y1 = stack.center_y - stack.width / 2, stack.center_y + stack.width / 2
    out = [
        (
            f"{stack.name}Back",
            (back, stack.width + 2 * side, stack.height),
            (f - n * (d + back / 2), stack.center_y, stack.height / 2),
            WOOD,
            True,
        ),
        (f"{stack.name}Top", (d, stack.width, 0.03), (cx, stack.center_y, stack.height - 0.015), WOOD, True),
    ]
    for k, y in enumerate((y0 - side / 2, y1 + side / 2)):
        out.append((f"{stack.name}Side{k}", (d, side, stack.height), (cx, y, stack.height / 2), WOOD, True))
    widths, heights = (0.030, 0.034, 0.028, 0.036, 0.032, 0.040), (0.21, 0.23, 0.20, 0.24, 0.22, 0.26)
    seed = sum(map(ord, stack.name))
    for i, top in enumerate(stack.levels):
        out.append((f"{stack.name}Board{i}", (d, stack.width, 0.03), (cx, stack.center_y, top - 0.015), WOOD, True))
        room = (stack.levels[i + 1] - 0.03 if i + 1 < len(stack.levels) else stack.height - 0.03) - top
        y, k = y0 + 0.004, seed + 3 * i
        # leave a gap here and there, as on real shelves
        stop = y1 - 0.004 - 0.12 * ((seed + i) % 3 == 0)
        while y + widths[k % 6] <= stop:
            w, h = widths[k % 6], min(heights[(2 * k + i) % 6], room - 0.02)
            depth = 0.16 + 0.01 * (k % 3)
            out.append((
                f"{stack.name}Book{i}_{k}",
                (depth, w, h),
                (f - n * (0.02 + depth / 2), y + w / 2, top + h / 2),
                BOOK_COLORS[(k * 7 + i) % len(BOOK_COLORS)],
                False,
            ))
            y += w + 0.002
            k += 1
    return out


def reception_boxes() -> list[Box]:
    """Return the reception counter of the dual-arm cart demo, moved into this world frame."""
    from isaaclab_arena_examples.library.dual_arm.mobile_base import reception_boxes as cart_reception

    out = []
    for name, size, (x, y, z), color, collision in cart_reception():
        # the cart demo's frame: (x, y) = (y_s1 + 0.05, 0.56 - x_s1)
        out.append((name, (size[1], size[0], size[2]), (0.56 - y, x - 0.05, z), color, collision))
    return out


def _overlaps(a: Box, lo, hi) -> bool:
    _, size, centre, _, _ = a
    c, h = np.asarray(centre), np.asarray(size) / 2
    return bool(np.all(c + h > lo) and np.all(c - h < hi))


def library_boxes(spec: ShelfSpec, reception: bool = True) -> tuple[list[Box], list[str]]:
    """Return the static room for a bookcase (without its books) and the names of room boxes left out.

    Args:
        spec: Working bookcase.
        reception: Add the reception counter.
    """
    work = shelf_boxes(spec)
    lo = np.array([SHELF_FRONT_X - 0.02, spec.span[0] - 0.06, 0.005])
    hi = np.array([SHELF_FRONT_X + spec.depth + 0.05, spec.span[1] + 0.06, spec.height])
    room, dropped = [], []
    for b in _s1_shell_and_atmosphere() + (reception_boxes() if reception else []):
        if b[0] not in ("Floor", "RearWall") and _overlaps(b, lo, hi):
            dropped.append(b[0])
        else:
            room.append(b)
    # an added bookcase goes as a whole when the working bookcase, or the aisle in front of it where the robot
    # works (its half width and a margin beyond each side panel), reaches it
    aisle_lo = np.array([SHELF_FRONT_X - spec.standoff - 0.45, spec.span[0] - 0.6, 0.005])
    aisle_hi = np.array([SHELF_FRONT_X, spec.span[1] + 0.6, spec.height])
    for stack in LIBRARY_STACKS:
        boxes = stack_boxes(stack)
        if any(_overlaps(b, lo, hi) or _overlaps(b, aisle_lo, aisle_hi) for b in boxes):
            dropped.append(stack.name)
        else:
            room += boxes
    return room + work, dropped


def to_robot(points, pose) -> np.ndarray:
    """Return world points in the frame of a robot at pose (x, y, yaw)."""
    x, y, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    p = np.asarray(points, float) - np.array([x, y, 0.0])
    return np.column_stack([c * p[..., 0] + s * p[..., 1], -s * p[..., 0] + c * p[..., 1], p[..., 2]]).reshape(
        np.shape(points)
    )


def to_world(points, pose) -> np.ndarray:
    """Return robot-frame points in the world for a robot at pose (x, y, yaw)."""
    x, y, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    p = np.asarray(points, float)
    return np.column_stack([c * p[..., 0] - s * p[..., 1] + x, s * p[..., 0] + c * p[..., 1] + y, p[..., 2]]).reshape(
        np.shape(points)
    )


def work_pose(spec: ShelfSpec, y: float) -> tuple[float, float, float]:
    """Return the robot pose (x, y, yaw) working at the bookcase with its origin at world ``y``."""
    return (SHELF_FRONT_X - spec.standoff, float(y), WORK_YAW)


def box_points(boxes, spacing: float = 0.01, region=None) -> np.ndarray:
    """Return surface points of colliding boxes, optionally clipped to a (lo, hi) region first."""
    from isaaclab_arena_examples.library.dual_arm.clearance import box_surface

    pts = []
    for _, size, centre, _, collision in boxes:
        if not collision:
            continue
        lo, hi = np.asarray(centre) - np.asarray(size) / 2, np.asarray(centre) + np.asarray(size) / 2
        if region is not None:
            lo, hi = np.maximum(lo, region[0]), np.minimum(hi, region[1])
        if np.all(hi > lo):
            pts.append(box_surface(lo, hi, spacing))
    return np.vstack(pts) if pts else np.zeros((0, 3))
