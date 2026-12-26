# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Two-handed shelving plan and robot camera checks that run without Isaac Sim."""

import numpy as np
import os
from pathlib import Path

import pytest

from isaaclab_arena_examples.library.dual_arm.shelving_plan import BookGeometry
from isaaclab_arena_examples.library.dual_arm.shelving_scene import row_books
from isaaclab_arena_examples.library.dual_arm.spread_plan import SpreadGeometry, spread_layout, spread_targets

ROBOT_DIR = Path(os.environ.get("DUAL_ARM_PROTO_DIR", "~/stl2usd/out/dual_arm_proto")).expanduser()
ROBOT_USD = ROBOT_DIR / "dual_arm_proto.usd"
needs_robot = pytest.mark.skipif(not ROBOT_USD.exists(), reason="stl2usd-robot output not found")


def test_slot_starts_too_narrow_and_opens_wide_enough():
    geometry, book = SpreadGeometry(), BookGeometry()
    layout = spread_layout(geometry)
    targets = spread_targets(layout, book, geometry)
    assert layout.slot_width < book.thickness
    # Open: wedge, armB's housing clearance, the book and 7 mm to the unmoved right row.
    assert targets["open_gap"] == pytest.approx(
        geometry.wedge_half + geometry.hand_half + geometry.book_clearance + book.thickness + geometry.right_clearance
    )
    assert targets["push"] == pytest.approx(targets["open_gap"] - layout.slot_width)
    # The pushed row still fits on the board once its 3 mm gaps are closed.
    left = [b for b in row_books(layout) if b[0].startswith("RowL")]
    left_end = min(c[0] - s[0] / 2 for _, s, c, _ in left)
    closed = layout.book_gap * (len(left) - 1)
    assert left_end - (targets["push"] - closed) > layout.center_x - 0.5 + 0.0125 + 0.02


@needs_robot
def test_wrist_camera_sits_above_and_behind_the_fingertips_like_the_rebot():
    pytest.importorskip("pxr")
    from isaaclab_arena_examples.library.dual_arm.cameras import FINGERTIP, wrist_camera_pose
    from isaaclab_arena_examples.library.dual_arm.kinematics import load_arm

    arm = load_arm(ROBOT_USD, "armA")
    pose = wrist_camera_pose(arm, np.zeros(6))
    tips = arm.tcp_pose(np.zeros(6))[0] + [0.0, -FINGERTIP, 0.0]
    offset = pose[:3, 3] - tips
    assert offset == pytest.approx((0.0131, 0.0886, 0.0609), abs=1e-3)  # beside, behind, above
    forward = -pose[:3, 2]  # USD cameras look along -Z
    assert np.degrees(np.arcsin(-forward[2])) == pytest.approx(26.1, abs=0.5)
    assert forward[1] < -0.85  # along the fingers (-Y at rest)


@needs_robot
def test_spread_plan_chains_and_puts_the_wedge_low_in_the_slot():
    pytest.importorskip("pxr")
    from isaaclab_arena_examples.library.dual_arm.kinematics import load_arm
    from isaaclab_arena_examples.library.dual_arm.spread_plan import FINGERTIP, plan_spread_shelving

    arm_a, arm_b = load_arm(ROBOT_USD, "armA"), load_arm(ROBOT_USD, "armB")
    geometry = SpreadGeometry()
    layout = spread_layout(geometry)
    segments, meta = plan_spread_shelving(arm_a, arm_b, layout)
    for prev, seg in zip(segments, segments[1:]):
        assert seg.targets(0)[0] == pytest.approx(prev.targets(prev.duration)[0], abs=1e-6), seg.name
        assert seg.targets(0)[1] == pytest.approx(prev.targets(prev.duration)[1], abs=1e-6), seg.name
    for seg in segments:
        for path, arm in ((seg.arm_a, arm_a), (seg.arm_b, arm_b)):
            assert np.all(path >= arm.lower - 1e-9) and np.all(path <= arm.upper + 1e-9), seg.name
    names = [s.name for s in segments]
    assert names.index("b_spread") < names.index("a_descend") < names.index("a_release") < names.index("b_exit")
    spread = next(s for s in segments if s.name == "b_spread")
    p, r = arm_b.tcp_pose(spread.arm_b[-1])
    tip = p + r @ np.array([0.0, -FINGERTIP, 0.0])
    assert tip[0] == pytest.approx(meta["spread"]["wedge_end_x"], abs=1e-3)
    assert tip[1] == pytest.approx(layout.spine_y - geometry.depth, abs=1e-3)
    assert tip[2] == pytest.approx(layout.board_z + geometry.tip_height, abs=1e-3)
    assert np.abs(r[:, 0] @ [0, 0, 1]) > 0.95  # the fingers close up-down: an upright wedge
    # armB holds still while armA brings the book in.
    for seg in segments[names.index("b_spread") + 1 : names.index("b_relieve")]:
        assert np.ptp(seg.arm_b, axis=0).max() < 1e-9, seg.name


@needs_robot
def test_spread_plan_keeps_the_arms_apart():
    pytest.importorskip("pxr")
    from isaaclab_arena_examples.library.dual_arm.clearance import arm_points, book_points, load_hulls, min_distance
    from isaaclab_arena_examples.library.dual_arm.kinematics import load_arm
    from isaaclab_arena_examples.library.dual_arm.spread_plan import plan_spread_shelving

    arm_a, arm_b = load_arm(ROBOT_USD, "armA"), load_arm(ROBOT_USD, "armB")
    hulls = load_hulls(ROBOT_USD, cart_box=((-0.8, -1.1, 0.0), (0.8, 0.5, 2.2)))
    book = BookGeometry()
    segments, _ = plan_spread_shelving(arm_a, arm_b, spread_layout())
    q_grip = next(s for s in segments if s.name == "a_close").arm_a[-1]
    p, r = arm_a.tcp_pose(q_grip)
    centre = np.array([book.center_x, book.spine_y + book.depth / 2, book.bottom_z + book.height / 2])
    held = (book_points(book.thickness, book.depth, book.height, 0.015) + centre - p) @ r
    names = [s.name for s in segments]
    holding = set(names[names.index("a_lift") : names.index("a_release")])
    for seg in segments:
        for t in np.linspace(0, seg.duration, 6):
            qa, qb, fa, fb = seg.targets(t)
            pa = arm_points(hulls, arm_a, qa, fa, held if seg.name in holding else None)
            pb = arm_points(hulls, arm_b, qb, fb)
            assert min_distance(pa, pb)[0] > 0.015, seg.name
