# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Bookcase parameters, room layout and frames of the two-wheeled dual-arm demos (no Isaac Sim needed)."""

import argparse
import json
import numpy as np

import pytest

from isaaclab_arena_examples.library.mobile_dual_arm.reach import interval
from isaaclab_arena_examples.library.mobile_dual_arm.robot import TRACK, WHEEL_RADIUS, wheel_rates
from isaaclab_arena_examples.library.mobile_dual_arm.shelf import (
    LIBRARY_STACKS,
    SHELF_FRONT_X,
    ShelfSpec,
    add_shelf_args,
    library_boxes,
    shelf_boxes,
    shelf_from_args,
    stack_boxes,
    stocked_row,
    to_robot,
    to_world,
    work_pose,
)


def test_spec_rejects_levels_too_close_for_the_books():
    with pytest.raises(AssertionError):
        ShelfSpec(levels=(0.3, 0.45))
    with pytest.raises(AssertionError):
        ShelfSpec(levels=(0.9, 0.5))


def test_spec_from_json_file_and_overrides(tmp_path):
    path = tmp_path / "shelf.json"
    path.write_text(json.dumps({"width": 1.6, "levels": [0.3, 0.7, 1.1], "depth": 0.35}))
    parser = argparse.ArgumentParser()
    add_shelf_args(parser)
    spec = shelf_from_args(parser.parse_args(["--shelf", str(path), "--shelf-width", "2.0"]))
    assert spec.width == 2.0 and spec.levels == (0.3, 0.7, 1.1) and spec.depth == 0.35
    spec = shelf_from_args(parser.parse_args(["--shelf-levels", "0.25,0.6,1.0,1.4"]))
    assert spec.levels == (0.25, 0.6, 1.0, 1.4) and spec.width == ShelfSpec().width
    assert ShelfSpec.from_json(spec.to_json()) == spec
    with pytest.raises(AssertionError):
        ShelfSpec.from_json({"breadth": 1.0})


@pytest.mark.parametrize("width", [0.6, 1.0, 2.2])
def test_rows_fill_the_board_and_leave_slots(width):
    spec = ShelfSpec(width=width)
    y0, y1 = spec.span
    for level in range(len(spec.levels)):
        books = stocked_row(spec, level, gaps={spec.center_y: 0.06})
        edges = [(b.center[1] - b.size[1] / 2, b.center[1] + b.size[1] / 2) for b in books]
        assert edges[0][0] >= y0 and edges[-1][1] <= y1
        gaps = [b[0] - a[1] for a, b in zip(edges, edges[1:])]
        assert min(gaps) >= spec.book_gap - 1e-9
        assert max(gaps) >= 0.06 - 1e-9  # the slot stays open
        for b in books:
            assert b.center[2] - b.size[2] / 2 == pytest.approx(spec.levels[level])
            assert b.center[0] - b.size[0] / 2 == pytest.approx(spec.spine_x)
            assert b.center[2] + b.size[2] / 2 < spec.levels[level] + spec.clear_height(level)


@pytest.mark.parametrize("width", [1.0, 2.0, 5.0])
def test_a_slot_has_exactly_its_width_wherever_it_is(width):
    spec = ShelfSpec(width=width)
    for slot_y in np.linspace(-width / 2 + 0.15, width / 2 - 0.15, 23):
        books = stocked_row(spec, 2, gaps={slot_y: 0.033}, start=1)
        edges = [(b.center[1] - b.size[1] / 2, b.center[1] + b.size[1] / 2) for b in books]
        assert max(hi for _, hi in edges if hi < slot_y) == pytest.approx(slot_y - 0.0165)
        assert min(lo for lo, _ in edges if lo > slot_y) == pytest.approx(slot_y + 0.0165)
        assert edges[0][0] >= spec.span[0]
        assert min(b[0] - a[1] for a, b in zip(edges, edges[1:])) >= spec.book_gap - 1e-9


def test_room_is_common_and_only_the_working_bookcase_changes():
    narrow, _ = library_boxes(ShelfSpec(width=1.0))
    wide, dropped = library_boxes(ShelfSpec(width=2.6))
    assert not any(b[0].startswith("ShelfA") for b in narrow)
    names = {b[0] for b in narrow}
    assert {"Floor", "RearWall", "SideWall", "ShelfBBoard", "ReceptionCounter"} <= names
    # a bookcase this wide reaches shelf B, which is left out
    assert "ShelfBBoard" in dropped and "ShelfBBoard" not in {b[0] for b in wide}
    assert {b[0] for b in narrow if not b[0].startswith("Work")} >= {b[0] for b in wide if not b[0].startswith("Work")}
    boards = [b for b in shelf_boxes(ShelfSpec()) if b[0].startswith("WorkBoard")]
    assert [b[2][2] + b[1][2] / 2 for b in boards] == pytest.approx(ShelfSpec().levels)
    assert all(b[2][0] - b[1][0] / 2 == pytest.approx(SHELF_FRONT_X) for b in boards)


def test_work_pose_puts_the_bookcase_in_front_of_the_arms():
    spec = ShelfSpec(standoff=0.5, center_y=0.3)
    pose = work_pose(spec, 0.3)
    front = to_robot(np.array([SHELF_FRONT_X, 0.3, 1.0]), pose)
    assert front == pytest.approx([-0.5, 0.0, 1.0])
    pts = np.random.default_rng(0).normal(size=(10, 3))
    assert to_world(to_robot(pts, pose), pose) == pytest.approx(pts)
    # world +y is the robot's -y when it faces the bookcase
    assert to_robot(np.array([SHELF_FRONT_X, 0.4, 0.0]), pose)[1] == pytest.approx(-0.1)


def test_wheel_rates():
    left, right = wheel_rates(0.3, 0.0)
    assert left == right == pytest.approx(-0.3 / WHEEL_RADIUS)  # positive wheel rate drives towards -Y
    left, right = wheel_rates(0.0, 1.0)
    assert left == pytest.approx(-right) and left == pytest.approx(-TRACK / 2 / WHEEL_RADIUS)


def test_interval_takes_the_longest_run():
    ys = np.round(np.arange(-0.5, 0.51, 0.1), 3)
    ok = np.array([0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1], bool)
    start, end, width = interval(ys, ok)
    assert (start, end) == pytest.approx((-0.1, 0.2)) and width == pytest.approx(0.4)
    assert interval(ys, np.zeros(len(ys), bool)) is None
    start, end, _ = interval(ys, np.ones(len(ys), bool))
    assert (start, end) == pytest.approx((-0.5, 0.5))


def test_added_bookcases_are_stocked_and_leave_the_work_aisle_whole():
    for stack in LIBRARY_STACKS:
        boxes = stack_boxes(stack)
        books = [b for b in boxes if "Book" in b[0]]
        assert books and not any(b[4] for b in books) and all(b[4] for b in boxes if "Book" not in b[0])
        # the books stand inside the bookcase, on its open side
        assert all(np.sign(b[2][0] - stack.front_x) == -stack.facing for b in books)
    _, dropped = library_boxes(ShelfSpec())
    assert dropped == []
    # a wider bookcase takes the neighbours it reaches, and the stacks in the aisle in front of it, as a whole
    boxes, dropped = library_boxes(ShelfSpec(width=2.0))
    names = {b[0] for b in boxes}
    for stack in LIBRARY_STACKS:
        kept = {b[0] for b in stack_boxes(stack)} & names
        assert (stack.name in dropped) == (not kept)
    assert "RowC" in dropped and "IslandNorthA" in dropped and "IslandSouthA" not in dropped
