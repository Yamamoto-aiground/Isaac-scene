# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Route, book truck and slot helpers of the two-wheeled shelving demo (no Isaac Sim needed)."""

import numpy as np

import pytest

from isaaclab_arena_examples.library.mobile_dual_arm import book_truck
from isaaclab_arena_examples.library.mobile_dual_arm.demo_plan import (
    BOOK,
    FINGER_OPEN_BOOK,
    NEIGHBOR_MAX,
    PULL,
    TOP_GRIP,
    axle_pose,
    held_book_points,
    legs_through,
    origin_pose,
    outline,
    plan_route,
    route_clearance,
    slot_from_books,
    stop_pose,
    truck_grip_pose,
)
from isaaclab_arena_examples.library.mobile_dual_arm.motion import level_config, level_joints
from isaaclab_arena_examples.library.mobile_dual_arm.robot import ROBOT_USD
from isaaclab_arena_examples.library.mobile_dual_arm.shelf import SHELF_FRONT_X, WORK_YAW, ShelfSpec, library_boxes

FOOTPRINT = (-0.349, 0.349, -0.45, 0.45)
"""Frame footprint of the robot seen from above (x0, x1, y0, y1) [m]."""


def test_truck_books_are_packed_without_overlap_between_the_side_plates():
    books = book_truck.books(BOOK)
    assert books[0].name == "Shelved" and np.isclose(books[0].y, book_truck.TARGET_Y)
    assert len(books) >= 8
    spans = sorted((b.y - b.size[1] / 2, b.y + b.size[1] / 2) for b in books)
    for (_, hi), (lo, _) in zip(spans, spans[1:]):
        assert np.isclose(lo - hi, book_truck.GAP)
    assert spans[0][0] >= book_truck.ROW_Y[0] and spans[-1][1] <= book_truck.ROW_Y[1]
    # the target's top stands clear of its neighbours for the fingers, and it comes out of the row in one pull
    assert max(b.size[2] for b in books[1:]) <= NEIGHBOR_MAX < BOOK[2] - 0.06
    assert PULL > max(b.size[2] for b in books[1:]) + 0.02
    assert FINGER_OPEN_BOOK > BOOK[1] / 2


def test_truck_books_lean_on_the_base():
    for b in book_truck.books(BOOK):
        # the book's bottom face centre sits on the base, half its depth down the slope from the front edge
        bottom = b.center - b.size[2] / 2 * book_truck.up()
        on_base = book_truck.front_point(b.y) + book_truck.DEPTH / 2 * book_truck.slope()
        assert np.allclose(bottom, on_base, atol=1e-3)
    r = book_truck.book_rotation()
    assert np.allclose(r.apply([0, 0, 1]), book_truck.up())
    # spines (book +X) face the arms (robot -X)
    assert r.apply([1, 0, 0])[0] < -0.9


def test_truck_stands_on_the_top_deck_inside_the_outline():
    lo, hi = book_truck.outer_bounds(BOOK)
    # the top deck spans x 0.105 to 0.345 behind the mast; the central post stands at y = 0, corner posts at |y| 0.42
    assert lo[0] >= 0.105 and hi[0] <= 0.37 and lo[1] > 0.02 and hi[1] < 0.42
    assert lo[2] >= book_truck.DECK_TOP - 1e-3
    poly = outline(FOOTPRINT)
    assert poly[:, 0].min() <= FOOTPRINT[0] and poly[:, 0].max() >= FOOTPRINT[1]
    assert poly[:, 1].min() <= FOOTPRINT[2] and poly[:, 1].max() >= max(FOOTPRINT[3], hi[1])


def test_held_book_points_are_the_truck_book_seen_from_the_grip():
    tcp = truck_grip_pose()
    world = held_book_points(tcp) @ tcp[1].T + tcp[0]
    target = book_truck.books(BOOK)[0]
    local = book_truck.book_rotation().inv().apply(world - target.center)
    assert np.allclose(local.min(axis=0), -np.array(BOOK) / 2, atol=1e-6)
    assert np.allclose(local.max(axis=0), np.array(BOOK) / 2, atol=1e-6)
    # the grip is on the book's top, as at the slot
    assert np.isclose(book_truck.up() @ (tcp[0] - target.center), TOP_GRIP.grip_height - BOOK[2] / 2, atol=1e-3)


@pytest.mark.skipif(not ROBOT_USD.exists(), reason="needs the stl2usd robot")
def test_level_configurations_keep_the_tool_level():
    from isaaclab_arena_examples.library.mobile_dual_arm.robot import load_arms

    chain = load_arms()["armB"]
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = np.append(rng.uniform(-1.5, 1.5, 4), rng.uniform(-0.5, 0.3))
        q, lift = level_joints(x)
        assert np.allclose(level_config(q, lift), x)
        _, r = chain.tcp_pose(q)
        # level: the tool's up axis stays vertical, whatever the turn about it
        assert np.allclose(r[:, 2], (0.0, 0.0, 1.0), atol=1e-6)


def test_legs_turn_the_short_way_and_wait_in_place():
    legs = legs_through([("hold", (0.0, 0.0, 3.0)), ("turn", (0.0, 0.0, -3.0))], (0.0, 0.0, 3.0), wait=1.5)
    assert legs[0].duration == 1.5
    assert abs(legs[1].end[2] - legs[1].start[2]) < np.pi


def test_axle_pose_round_trip_and_turning_in_place_swings_the_origin():
    pose = (0.4, -1.2, 0.7)
    assert np.allclose(origin_pose(axle_pose(pose)), pose)
    axle = axle_pose(pose)
    turned = origin_pose((axle[0], axle[1], axle[2] + np.pi / 2))
    assert np.allclose(axle_pose(turned)[:2], axle[:2])
    assert np.hypot(turned[0] - pose[0], turned[1] - pose[1]) > 0.3


def test_route_drives_along_the_robot_y_axis_and_clears_the_room():
    spec = ShelfSpec()
    stop = stop_pose(spec, 0.0, -0.25)
    assert np.isclose(stop[0], SHELF_FRONT_X - spec.standoff) and np.isclose(stop[2], WORK_YAW)
    legs = plan_route(stop)
    for a, b in zip(legs, legs[1:]):
        assert np.allclose(a.end, b.start)
    end = np.asarray(origin_pose(legs[-1].end))
    assert np.allclose(end[:2], stop[:2]) and np.isclose(np.cos(end[2] - stop[2]), 1.0)
    for leg in legs:
        start, finish = np.asarray(leg.start), np.asarray(leg.end)
        move = finish[:2] - start[:2]
        if np.linalg.norm(move) < 1e-6:
            continue
        # a differential drive only moves straight: no turning while driving, and along (-sin yaw, cos yaw)
        assert np.isclose(start[2], finish[2])
        forward = np.array([-np.sin(start[2]), np.cos(start[2])])
        assert np.isclose(abs(forward @ move), np.linalg.norm(move))
    boxes, _ = library_boxes(spec, reception=True)
    gap = route_clearance(legs, outline(FOOTPRINT, pad=0.01), boxes, step=0.1)
    assert gap["gap_m"] > 0.05, gap


def test_slot_from_books_finds_the_gap_in_the_robot_frame():
    spec = ShelfSpec()
    t = 0.03
    books = {
        "left": (np.array([SHELF_FRONT_X + 0.1, -0.05 - t / 2, 1.0]), t),
        "right": (np.array([SHELF_FRONT_X + 0.1, 0.01 + t / 2, 1.0]), t),
        "far": (np.array([SHELF_FRONT_X + 0.1, 0.5, 1.0]), t),
    }
    pose = stop_pose(spec, -0.02, 0.25)
    y_r, width, centre = slot_from_books(spec, books, pose, -0.02)
    assert np.isclose(width, 0.06) and np.isclose(centre, -0.02)
    # robot yaw pi: robot y = stop y - world y
    assert np.isclose(y_r, pose[1] - centre)
