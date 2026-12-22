# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Kinematics, scene layout and plan checks that run without Isaac Sim."""

import numpy as np
import os
from pathlib import Path

import pytest

from isaaclab_arena_examples.library.dual_arm.shelving_scene import ShelfLayout, row_books, s1_to_robot

ROBOT_DIR = Path(os.environ.get("DUAL_ARM_PROTO_DIR", "~/stl2usd/out/dual_arm_proto")).expanduser()
ROBOT_USD = ROBOT_DIR / "dual_arm_proto.usd"
needs_robot = pytest.mark.skipif(not ROBOT_USD.exists(), reason="stl2usd-robot output not found")


def test_row_leaves_the_slot_open_and_books_do_not_overlap():
    layout = ShelfLayout()
    books = sorted(row_books(layout), key=lambda b: b[2][0])
    edges = [(c[0] - s[0] / 2, c[0] + s[0] / 2) for _, s, c, _ in books]
    gaps = [b[0] - a[1] for a, b in zip(edges, edges[1:])]
    assert min(gaps) > 0
    assert max(gaps) == pytest.approx(layout.slot_width)
    slot = edges[len(edges) // 2 - 1][1], edges[len(edges) // 2][0]
    assert np.mean(slot) == pytest.approx(layout.slot_x)
    for _, size, centre, _ in books:
        assert centre[1] + size[1] / 2 == pytest.approx(layout.spine_y)
        assert size[2] <= layout.max_neighbor_height
        assert centre[2] - size[2] / 2 == pytest.approx(layout.board_z)


def test_s1_shelf_a_becomes_the_working_shelf():
    layout = ShelfLayout()
    to_robot = s1_to_robot(layout)
    x, y, z = to_robot((1.16, 0.0, 0.86))  # S1 shelf A board front edge, top surface
    assert (x, y, z) == pytest.approx((layout.center_x, layout.front_y, layout.board_z))


@needs_robot
def test_fk_matches_usd_rest_pose_and_ik_round_trips():
    pytest.importorskip("pxr")
    from isaaclab_arena_examples.library.dual_arm.kinematics import load_arm

    arm = load_arm(ROBOT_USD, "armB")
    p, r = arm.tcp_pose(np.zeros(6))
    # Closed fingertips of armB end at y = -515.3 mm in the STL; the TCP is 22 mm behind them.
    assert p == pytest.approx((-0.175, -0.4933, 0.9961), abs=1e-3)
    assert r == pytest.approx(np.eye(3))
    rng = np.random.default_rng(3)
    for _ in range(5):
        q = rng.uniform(arm.lower, arm.upper)
        target = arm.tcp_pose(q)
        sol = arm.ik(*target, [np.zeros(6)] + [rng.uniform(arm.lower, arm.upper) for _ in range(10)])
        assert sol is not None
        assert arm.tcp_pose(sol)[0] == pytest.approx(target[0], abs=1e-3)


@needs_robot
def test_plan_solves_and_paths_are_continuous():
    pytest.importorskip("pxr")
    from isaaclab_arena_examples.library.dual_arm.kinematics import load_arm
    from isaaclab_arena_examples.library.dual_arm.shelving_plan import plan_shelving

    arm_a, arm_b = load_arm(ROBOT_USD, "armA"), load_arm(ROBOT_USD, "armB")
    layout = ShelfLayout()
    segments, meta = plan_shelving(arm_a, arm_b, layout)
    straight = {"a_approach", "a_lift", "a_pull", "a_insert", "a_retreat", "a_to_push", "a_push", "a_push_back"}
    for seg in segments:
        for path, arm in ((seg.arm_a, arm_a), (seg.arm_b, arm_b)):
            assert np.all(path >= arm.lower - 1e-9) and np.all(path <= arm.upper + 1e-9), seg.name
        if seg.name in straight:  # straight tool moves are dense IK samples on one branch
            assert np.abs(np.diff(seg.arm_a, axis=0)).max() < np.radians(10), seg.name
    # Segments chain: each starts where the previous one ended.
    for prev, seg in zip(segments, segments[1:]):
        assert seg.targets(0)[0] == pytest.approx(prev.targets(prev.duration)[0], abs=1e-6)
        assert seg.targets(0)[1] == pytest.approx(prev.targets(prev.duration)[1], abs=1e-6)
    # The book ends turned towards the aisle in the slot.
    insert = next(s for s in segments if s.name == "a_insert")
    p, r = arm_a.tcp_pose(insert.arm_a[-1])
    assert p == pytest.approx(meta["insert_end_tcp"], abs=1e-3)
    assert (r @ [0, -1, 0])[1] < 0  # tool points into the shelf (-Y)


@needs_robot
def test_plan_keeps_the_arms_apart_and_off_the_cart():
    pytest.importorskip("pxr")
    from isaaclab_arena_examples.library.dual_arm.clearance import (
        add_boxes,
        arm_points,
        book_points,
        load_hulls,
        min_distance,
    )
    from isaaclab_arena_examples.library.dual_arm.kinematics import load_arm
    from isaaclab_arena_examples.library.dual_arm.shelving_plan import BookGeometry, plan_shelving
    from isaaclab_arena_examples.library.dual_arm.shelving_scene import room_boxes

    arm_a, arm_b = load_arm(ROBOT_USD, "armA"), load_arm(ROBOT_USD, "armB")
    layout = ShelfLayout()
    boxes, _ = room_boxes(layout)
    obstacles = [(size, centre) for name, size, centre, _, collision in boxes if collision and name != "Floor"]
    obstacles += [(size, centre) for _, size, centre, _ in row_books(layout)]
    hulls = add_boxes(load_hulls(ROBOT_USD, cart_box=((-0.8, -1.1, 0.0), (0.8, 0.5, 2.2))), obstacles)
    book = BookGeometry()
    segments, _ = plan_shelving(arm_a, arm_b, layout, book)
    q_grip = next(s for s in segments if s.name == "a_close").arm_a[-1]
    p, r = arm_a.tcp_pose(q_grip)
    centre = np.array([book.center_x, book.spine_y + book.depth / 2, book.bottom_z + book.height / 2])
    held = (book_points(book.thickness, book.depth, book.height, 0.015) + centre - p) @ r
    holding = {"a_lift", "a_pull", "a_swing_up", "a_swing_down", "a_insert"}
    # In the bin the fingers and the book pass a few mm from the neighbouring books by design, and the
    # book slides into the slot with 7 mm on each side (the neighbours did not move in the physics run).
    in_bin = {"a_approach", "a_close", "a_lift", "a_pull"}
    at_slot = {"a_insert", "a_release", "a_retreat"}
    base = {"base_link": hulls.links["base_link"]}
    for seg in segments:
        for t in np.linspace(0, seg.duration, 6):
            qa, qb, fa, fb = seg.targets(t)
            pa = arm_points(hulls, arm_a, qa, fa, held if seg.name in holding else None)
            pb = arm_points(hulls, arm_b, qb, fb)
            assert min_distance(pa, pb)[0] > 0.015, seg.name
            assert min_distance(pb, hulls.cart_tree, exclude=("armB_link1",))[0] > 0.015, seg.name
            for arm, pts in (("armA", pa), ("armB", pb)):
                off_base = {k: v for k, v in pts.items() if k not in (f"{arm}_link1", f"{arm}_link2")}
                assert min_distance(off_base, base)[0] > 0.015, (seg.name, arm)
            if seg.name not in in_bin:
                limit = 0.003 if seg.name in at_slot else 0.015
                assert min_distance(pa, hulls.cart_tree, exclude=("armA_link1",))[0] > limit, seg.name
