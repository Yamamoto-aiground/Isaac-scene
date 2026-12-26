# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A slanted book truck on the robot's top deck, packed with books, as the robot carries them to the shelves.

The truck's base slopes down towards its back plate (robot +X, away from the arms), so the books lean back on it
like on a library book truck, spines towards the arms, packed side by side along y on armB's half of the deck. Its
back and sides enclose the books up to their tops; it is open at the top and towards the arms.
The book to shelve is thicker and taller than the rest: its top stands clear of its neighbours, where armB's
fingers take it. Everything is in the robot frame; nothing here needs Isaac Sim.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from scipy.spatial.transform import Rotation

DECK_TOP = 0.855
"""Top of the robot's top deck above the floor [m] (the deck spans x 0.105 to 0.345 behind the mast)."""
TILT = np.radians(15.0)
"""Lean of the books: the truck's base slopes down by this towards the back plate [rad]."""
BASE_DEPTH = 0.185
"""Length of the base along its slope [m] (the books are 180 mm deep)."""
BOARD = 0.01
"""Thickness of the truck's base, back and side plates [m]."""
BACK_HEIGHT = 0.17
"""Height of the back and side plates along the books [m]: they enclose the row up to its books' tops, open only
at the top and towards the arms, where armB takes a book."""
FRONT_X = 0.12
"""Robot-frame x of the base's front edge, where the spines stand [m] (the deck starts at x 0.105)."""
FRONT_Z = DECK_TOP + BOARD / np.cos(TILT) + BASE_DEPTH * np.sin(TILT)
"""Height of the base's front edge: its back edge rests on the deck [m]."""
ROW_Y = (0.035, 0.40)
"""Extent of the row along y, between the side plates [m]: clear of the deck's centre post (y = 0) and its corner
posts (|y| from 0.42)."""
TARGET_Y = 0.16
"""Centre y of the book to shelve [m]: where armB reaches it turned round (see the README)."""
ROW_HEIGHTS = (0.19, 0.185, 0.195, 0.18, 0.19)
"""Heights of the other books, cycled [m]: below armB's fingers on the target's top."""
ROW_WIDTHS = (0.030, 0.034, 0.028, 0.036, 0.032)
"""Thicknesses of the other books, cycled [m]."""
GAP = 0.002
"""Gap between neighbouring books [m]."""
DEPTH = 0.18
"""Book depth (spine to fore-edge) [m]."""


@dataclass(frozen=True)
class TruckBook:
    """One book in the truck."""

    name: str
    size: tuple[float, float, float]
    """(depth, thickness, height) [m]."""
    y: float
    """Centre y [m]."""

    @property
    def center(self) -> np.ndarray:
        return front_point(self.y) + DEPTH / 2 * slope() + (self.size[2] / 2 + 0.0005) * up()


def up() -> np.ndarray:
    """Return the books' up axis (along their spines), leaning back towards +X."""
    return np.array([np.sin(TILT), 0.0, np.cos(TILT)])


def slope() -> np.ndarray:
    """Return the direction down the base, from the spines to the back plate."""
    return np.array([np.cos(TILT), 0.0, -np.sin(TILT)])


def front_point(y: float) -> np.ndarray:
    """Return the point on the base's front edge (top surface) at ``y``."""
    return np.array([FRONT_X, y, FRONT_Z])


def part_rotation() -> Rotation:
    """Return the rotation of the truck's plates (local x down the slope, local z along the books)."""
    return Rotation.from_euler("y", TILT)


def book_rotation() -> Rotation:
    """Return the rotation of the books: spine (local +X) towards the arms (-X), leaning back."""
    return Rotation.from_euler("y", TILT) * Rotation.from_euler("z", np.pi)


def books(target_size) -> list[TruckBook]:
    """Return the packed row, the target (named ``Shelved``) first, its neighbours outwards to the side plates."""
    out = [TruckBook("Shelved", tuple(target_size), TARGET_Y)]
    k = 0
    for side in (-1.0, 1.0):
        edge = TARGET_Y + side * target_size[1] / 2
        while True:
            w, h = ROW_WIDTHS[k % len(ROW_WIDTHS)], ROW_HEIGHTS[k % len(ROW_HEIGHTS)]
            y = edge + side * (GAP + w / 2)
            if not (ROW_Y[0] <= y - w / 2 and y + w / 2 <= ROW_Y[1]):
                break
            out.append(TruckBook(f"Truck{k}", (DEPTH, w, h), float(y)))
            edge = y + side * w / 2
            k += 1
    return out


def parts() -> list[tuple[str, tuple, np.ndarray, Rotation]]:
    """Return the truck as (name, size, centre, rotation) boxes; plate sizes are in their local axes."""
    a, d = up(), slope()
    y0, y1 = ROW_Y
    cy, length = (y0 + y1) / 2, y1 - y0 + 2 * BOARD
    f = front_point(cy)
    r = part_rotation()
    side_depth = BASE_DEPTH + BOARD
    out = [
        ("base", (BASE_DEPTH, length, BOARD), f + BASE_DEPTH / 2 * d - BOARD / 2 * a, r),
        # raised by its own lean so that its lower back corner stays on the deck
        (
            "back",
            (BOARD, length, BACK_HEIGHT),
            f + (BASE_DEPTH + BOARD / 2) * d + (BACK_HEIGHT / 2 - BOARD + BOARD * np.tan(TILT)) * a,
            r,
        ),
    ]
    for name, y in (("side_lo", y0 - BOARD / 2), ("side_hi", y1 + BOARD / 2)):
        centre = front_point(y) + side_depth / 2 * d + (BACK_HEIGHT / 2 - BOARD + BOARD * np.tan(TILT)) * a
        out.append((name, (side_depth, BOARD, BACK_HEIGHT), centre, r))
    # a block under the raised front edge, down to the deck
    top = FRONT_Z - BOARD / np.cos(TILT) - 0.03 * np.tan(TILT)
    foot = np.array([FRONT_X + 0.015, cy, (top + DECK_TOP) / 2])
    out.append(("foot", (0.03, length, top - DECK_TOP), foot, Rotation.identity()))
    return out


def box_points(size, centre, rotation: Rotation, spacing: float = 0.01) -> np.ndarray:
    """Return surface points of a box of local ``size`` at ``centre`` turned by ``rotation``."""
    from isaaclab_arena_examples.library.dual_arm.clearance import box_surface

    half = np.asarray(size, float) / 2
    return rotation.apply(box_surface(-half, half, spacing)) + np.asarray(centre, float)


def tree(target_size, with_target: bool, with_books: bool = True):
    """Return a cKDTree of the truck's surface points, with its books and optionally the target."""
    from scipy.spatial import cKDTree

    pts = [box_points(s, c, r) for _, s, c, r in parts()]
    if with_books:
        for b in books(target_size):
            if b.name != "Shelved" or with_target:
                pts.append(box_points(b.size, b.center, book_rotation()))
    return cKDTree(np.vstack(pts))


def outer_bounds(target_size) -> tuple[np.ndarray, np.ndarray]:
    """Return the (lo, hi) corners of everything in the truck, robot frame."""
    pts = [box_points(s, c, r, 0.02) for _, s, c, r in parts()]
    pts += [box_points(b.size, b.center, book_rotation(), 0.02) for b in books(target_size)]
    pts = np.vstack(pts)
    return pts.min(axis=0), pts.max(axis=0)
