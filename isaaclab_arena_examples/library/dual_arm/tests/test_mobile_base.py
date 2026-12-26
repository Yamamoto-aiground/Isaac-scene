# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from isaaclab_arena_examples.library.dual_arm.mobile_base import (
    START_POSE,
    base_transform,
    footprint,
    plan_route,
    reception_boxes,
    route_clearance,
    route_duration,
    route_state,
)
from isaaclab_arena_examples.library.dual_arm.shelving_scene import room_boxes
from isaaclab_arena_examples.library.dual_arm.spread_plan import spread_layout


def test_route_runs_from_the_reception_counter_to_the_shelving_pose():
    legs = plan_route()
    pose, vel, _ = route_state(legs, 0.0)
    assert np.allclose(pose, START_POSE) and np.allclose(vel, 0)
    pose, vel, name = route_state(legs, route_duration(legs))
    assert np.allclose(pose, 0) and np.allclose(vel, 0) and name == "arrive"
    # the legs chain, and each starts and stops at rest
    for a, b in zip(legs, legs[1:]):
        assert np.allclose(a.end, b.start)
        assert np.allclose(b.state(0.0)[1], 0) and np.allclose(a.state(a.duration)[1], 0)
    # the cart starts facing the counter (its front, -Y of the robot frame, points at the counter)
    counter = next(b for b in reception_boxes() if b[0] == "ReceptionCounter")
    front = base_transform(START_POSE)[:2, :2] @ np.array([0.0, -1.0])
    to_counter = np.array(counter[2][:2]) - np.array(START_POSE[:2])
    assert np.dot(front, to_counter / np.linalg.norm(to_counter)) > 0.99


def test_route_keeps_to_the_speed_limits():
    legs = plan_route(speed=0.35, accel=0.25, turn_rate=np.radians(45))
    times = np.arange(0.0, route_duration(legs), 0.01)
    vel = np.array([route_state(legs, t)[1] for t in times])
    assert np.linalg.norm(vel[:, :2], axis=1).max() <= 0.35 + 1e-6
    assert np.abs(vel[:, 2]).max() <= np.radians(45) + 1e-6
    acc = np.diff(vel, axis=0) / 0.01
    assert np.linalg.norm(acc[:, :2], axis=1).max() <= 0.25 * 1.01


def test_route_clears_the_furniture():
    legs = plan_route()
    boxes = room_boxes(spread_layout())[0] + reception_boxes()
    # everything but the final approach, which stops 43 mm short of the shelf board by design
    clear = route_clearance(legs[:-2], boxes, step=0.1)
    assert clear["gap_m"] > 0.10, clear
    arrived = route_clearance(legs[-1:], boxes, step=1.0, final_leg=None)
    assert 0.03 < arrived["gap_m"] < 0.06 and arrived["box"] == "ShelfABoard", arrived


def test_footprint_turns_with_the_cart():
    corners = footprint((1.0, 2.0, np.pi / 2))
    # a quarter turn maps the robot's -Y front to +X
    assert np.isclose(corners[:, 0].max(), 1.0 + 0.557)
    assert np.isclose(corners[:, 1].min(), 2.0 - 0.458)
