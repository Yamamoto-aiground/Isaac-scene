# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Plan the shelving demo of the two-wheeled robot: drive from the reception, open a slot, shelve the book.

The robot carries its books packed in a slanted book truck on its top deck, behind the mast (``book_truck``). At
the bookcase armB turns round (joint 1 at about 135 degrees), draws the book to shelve out of the truck by its top,
straightens it and swings it to beside itself with the tool kept level (the book stays upright and only turns
about the vertical). The lift then moves to the one position that serves the rest (``work_lift``): armA turns its
closed gripper into an upright wedge, puts it into the narrow slot and pushes the books on its side away; the robot
rolls along the bookcase until the slot is in front of armB, which carries the book to it, slides it in and pushes
the spine flush. (Holding the slot open with armA while armB shelves is out of reach: armA's wedge reaches slots
only on its side of the robot, armB's insertion only on its own.) Arm plans are in the robot frame at a stop; the
route is in the world frame. Nothing here needs Isaac Sim.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from isaaclab_arena_examples.library.dual_arm.cameras import FINGERTIP
from isaaclab_arena_examples.library.dual_arm.mobile_base import Leg, _duration, _polygon_distance
from isaaclab_arena_examples.library.mobile_dual_arm import book_truck
from isaaclab_arena_examples.library.mobile_dual_arm.motion import (
    LevelPathChecker,
    Plan,
    PlanningError,
    add_level_path,
    level_config,
    level_joints,
    level_path,
    line_path,
    solve_grip,
    waypoint_path,
)
from isaaclab_arena_examples.library.mobile_dual_arm.reach import Tool
from isaaclab_arena_examples.library.mobile_dual_arm.robot import ARMS, AXLE, LIFT_RANGE, raised
from isaaclab_arena_examples.library.mobile_dual_arm.shelf import SHELF_FRONT_X, WORK_YAW, ShelfSpec, to_robot

BOOK = (0.18, 0.045, 0.26)
"""The book to shelve (depth, thickness, height) [m]: thicker and taller than the row's books."""
SLOT_WIDTH = 0.033
"""Clear width of the slot before armA opens it: the 27 mm wedge fits, the 45 mm book does not."""
PUSH = 0.042
"""How far armA's wedge moves the books on its side [m].

The books move less than this because they turn; a single book at the end of a row turns about 10 degrees and
opens the slot least, so the push is sized for it."""
NEIGHBOR_MAX = 0.195
"""Height cap of the row's books on the working level, below armB's gripper on the book's top [m]."""
TOP_GRIP = Tool("top", 0.0, BOOK[2] - 0.018)
"""armB holds the book level by its top: TCP 18 mm below the top edge."""
TOP_GRIP_DEPTH = 0.05
"""armB's TCP behind the spine: as deep as the gripper body allows (it starts 51 mm behind the TCP and would
land on the book's top), so the book's centre of mass is 40 mm ahead of the grip [m]."""
BOOK_SQUEEZE = 0.030
"""armB's commanded finger travel past the book faces (about 90 N per finger of the drive's 100 N; it gives
3000 N/m): the book, held 40 mm behind its centre of mass, pivots in a weaker grip while armB swings it round [m]."""
WEDGE = Tool("wedge", -15.0, 0.078, roll_deg=90.0)
"""armA's closed fingers stacked upright (27 mm across, 47 mm tall), tipped 15 degrees down; TCP 78 mm above the board
(the lower finger with its rack reaches 59 mm below the TCP)."""
WEDGE_DEPTH = 0.012
"""TCP of the wedge behind the spines [m]."""
REAR_LEVEL = Tool("rear", 0.0, TOP_GRIP.grip_height, yaw_deg=180.0)
"""TOP_GRIP turned round (the tool along +X): armB's level pose over the truck."""
TRUCK_GRIP = Tool("truck", -float(np.degrees(book_truck.TILT)), TOP_GRIP.grip_height, yaw_deg=180.0)
"""armB holds the book in the truck as TOP_GRIP does at the slot, turned round (tool along +X) and tipped down with
the book's lean."""
TRUCK_APPROACH = 0.06
"""The open fingers come down onto the book's top along its spine from this far [m]."""
PULL = 0.23
"""armB draws the book up along its spine this far: its bottom then clears its neighbours' tops by 35 mm [m]."""
FINGER_OPEN_BOOK = BOOK[1] / 2 + 0.0045
"""armB's per-finger opening around the book [m]."""
INSERT_APPROACH = 0.205
"""armB starts the insertion this far out: the book's front 25 mm before the row's spines [m]."""
HOLD = dict(x=(-0.33, -0.34), dy=(0.0, 0.05, 0.10))
"""TCP x and y offsets from the insertion's y (robot frame) tried for holding the book, level, while armA opens the
slot and the robot rolls: the book's front stays 120 mm off the bookcase front, behind where it goes in [m]."""
RETRIEVE_APPROACH = 0.12
"""To take the book back out, armB's open fingers slide over its top from this far out of the bookcase [m]."""
SPINE_CLEAR = 0.015
"""The open fingertips back off this far beyond the spine before closing to push it [m]."""
INSERT_HOVER = 0.035
"""The book slides in this high above the board (it hangs a few degrees nose-down from the 40 mm lever of
its weight), then is set down, which levels it on the board [m]."""
LIFT_STEP = 0.02
"""Spacing of the lift positions tried when one lift must serve several moves [m]."""


def truck_grip_pose() -> tuple[np.ndarray, np.ndarray]:
    """Return armB's grip TCP (position, rotation) on the book in the truck."""
    tcp = book_truck.front_point(book_truck.TARGET_Y) + TOP_GRIP_DEPTH * book_truck.slope()
    return tcp + TRUCK_GRIP.grip_height * book_truck.up(), TRUCK_GRIP.rotation


def held_book_points(tcp_pose) -> np.ndarray:
    """Return the truck book's surface points in the TCP frame of a grip pose (position, rotation) on it."""
    target = book_truck.books(BOOK)[0]
    p, r = tcp_pose
    return (book_truck.box_points(BOOK, target.center, book_truck.book_rotation(), 0.012) - p) @ r


def outline(footprint, pad: float = 0.0) -> np.ndarray:
    """Return the robot outline seen from above (robot frame) as a convex polygon (the truck is on a deck, inside)."""
    x0, x1, y0, y1 = footprint
    return np.array([[x0 - pad, y0 - pad], [x1 + pad, y0 - pad], [x1 + pad, y1 + pad], [x0 - pad, y1 + pad]])


def _merge_trees(*trees):
    """Return one cKDTree of the points of several trees (None entries skipped)."""
    from scipy.spatial import cKDTree

    return cKDTree(np.vstack([t.data for t in trees if t is not None]))


def _lifts(lo: float, hi: float, high_first: bool = True) -> list[float]:
    lifts = np.round(np.arange(max(lo, LIFT_RANGE[0]), min(hi, LIFT_RANGE[1]) + 1e-9, LIFT_STEP), 3)
    return list(lifts[::-1] if high_first else lifts)


def _rel(chain, z: float, lift: float) -> tuple[float]:
    """Return ``solve_grip``'s relative height that puts the TCP at height ``z`` with the lift at ``lift``."""
    return (z - chain.base[2] - lift,)


# --- route ---------------------------------------------------------------------------------------------------
START_POSE = (-0.89, -2.25, np.pi / 2)
"""At the reception counter, facing it (world x, y, yaw)."""
CROSS_Y = -1.10
"""World y of the axle on the cross-aisle drive from the counter side to the bookcase side [m]."""


def axle_pose(pose) -> tuple[float, float, float]:
    """Return the pose (x, y, yaw) of the wheel axle's midpoint for a robot origin pose."""
    x, y, yaw = map(float, pose)
    c, s = np.cos(yaw), np.sin(yaw)
    return (x + c * AXLE[0] - s * AXLE[1], y + s * AXLE[0] + c * AXLE[1], yaw)


def origin_pose(axle) -> tuple[float, float, float]:
    """Return the robot origin pose (x, y, yaw) for a pose of the wheel axle's midpoint."""
    x, y, yaw = map(float, axle)
    c, s = np.cos(yaw), np.sin(yaw)
    return (x - c * AXLE[0] + s * AXLE[1], y - s * AXLE[0] - c * AXLE[1], yaw)


def plan_route(
    stop,
    start=START_POSE,
    cross_y=CROSS_Y,
    *,
    speed=0.30,
    accel=0.25,
    turn_rate=np.radians(40),
    turn_accel=np.radians(50),
    wait=1.5,
) -> list[Leg]:
    """Return the drive from the counter to a stop at the bookcase as turns in place and straight drives.

    The legs are poses of the wheel axle's midpoint (see ``origin_pose``): the robot turns in place about it and
    drives along its Y axis, so a straight leg keeps the yaw and moves along (-sin yaw, cos yaw).

    Args:
        stop: Robot origin pose (x, y, yaw) at the bookcase.
        start: Robot origin pose at the counter.
        cross_y: World y of the axle during the cross-aisle drive.
        speed, accel: Peak drive speed [m/s] and acceleration [m/s^2].
        turn_rate, turn_accel: Peak turn rate [rad/s] and acceleration [rad/s^2].
        wait: Seconds standing still at the start.
    """
    x0, y0, yaw0 = axle_pose(start)
    xs, ys, yaws = axle_pose(stop)
    poses = [
        ("wait_at_reception", (x0, y0, yaw0)),
        # turn toward yaw 0, not pi: turning about the axle swings the tray away from the counter, not into it
        ("turn_from_reception", (x0, y0, 0.0)),
        ("drive_to_cross_aisle", (x0, cross_y, 0.0)),
        ("turn_to_cross", (x0, cross_y, np.pi / 2)),
        ("cross_aisle", (xs, cross_y, np.pi / 2)),
        ("turn_to_bookcase", (xs, cross_y, yaws)),
        ("drive_along_bookcase", (xs, ys, yaws)),
    ]
    return legs_through(poses, (x0, y0, yaw0), speed, accel, turn_rate, turn_accel, wait)


def legs_through(poses, start, speed=0.30, accel=0.25, turn_rate=np.radians(40), turn_accel=np.radians(50), wait=1.5):
    """Return minimum-jerk legs through named poses (a pose equal to the previous one is a wait)."""
    legs, previous = [], tuple(map(float, start))
    for name, pose in poses:
        # turn the short way: keep the yaw within pi of the previous one
        pose = (pose[0], pose[1], previous[2] + (pose[2] - previous[2] + np.pi) % (2 * np.pi) - np.pi)
        distance = float(np.hypot(pose[0] - previous[0], pose[1] - previous[1]))
        turn = float(pose[2] - previous[2])
        duration = max(_duration(distance, speed, accel), _duration(turn, turn_rate, turn_accel))
        legs.append(Leg(name, previous, tuple(map(float, pose)), float(duration if duration > 0 else wait)))
        previous = tuple(map(float, pose))
    return legs


def route_clearance(legs, polygon, boxes, step: float = 0.05):
    """Return the smallest gap between the robot outline and the furniture along axle legs, seen from above.

    Only colliding boxes standing on the floor count; the working bookcase is judged too (the robot drives
    along it at the standoff).
    """
    rects = []
    for name, size, centre, _, collision in boxes:
        if not collision or centre[2] + size[2] / 2 < 0.02 or name == "Floor":
            continue
        hx, hy, cx, cy = size[0] / 2, size[1] / 2, centre[0], centre[1]
        rects.append((name, np.array([[cx - hx, cy - hy], [cx + hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy]])))
    lo = np.array([r.min(axis=0) for _, r in rects]).reshape(-1, 2)
    hi = np.array([r.max(axis=0) for _, r in rects]).reshape(-1, 2)
    radius = float(np.linalg.norm(polygon, axis=1).max())
    best = dict(gap_m=np.inf, leg=None, box=None)
    for leg in legs:
        for t in np.arange(0.0, leg.duration + 1e-9, step):
            x, y, yaw = origin_pose(leg.state(t)[0])
            c, s = np.cos(yaw), np.sin(yaw)
            poly = polygon @ np.array([[c, s], [-s, c]]) + np.array([x, y])
            # only boxes closer than the outline's radius plus the best gap so far can set a new best
            near = np.linalg.norm(np.maximum(np.maximum(lo - (x, y), (x, y) - hi), 0.0), axis=1)
            for i in np.flatnonzero(near < radius + min(best["gap_m"], 1.0)):
                name, rect = rects[i]
                gap = _polygon_distance(poly, rect)
                if gap < best["gap_m"]:
                    best = dict(gap_m=float(gap), leg=leg.name, box=name)
    return best


def stop_pose(spec: ShelfSpec, slot_y_world: float, slot_y_robot: float):
    """Return the work pose that puts the slot at robot-frame y ``slot_y_robot``."""
    return (SHELF_FRONT_X - spec.standoff, float(slot_y_world + slot_y_robot), WORK_YAW)


# --- arm plans -----------------------------------------------------------------------------------------------
@dataclass
class StepPlan:
    plan: Plan
    meta: dict
    paths: dict | None = None
    """Joint paths a later step reuses (``plan_pick`` gives them to ``plan_return``)."""


def spread_moves(chain, lift: float, q_in, push_sign: float):
    """Return armA's joint paths from the wedge in the slot (``q_in``): push, release, out of the bookcase."""
    push = line_path(chain, lift, q_in, (0.0, push_sign * PUSH, 0.0), step=0.002)
    back = line_path(chain, lift, push[-1], (0.0, -push_sign * 0.004, 0.0), step=0.002)
    out = line_path(chain, lift, back[-1], (0.12, 0.0, 0.0))
    return push, back, out


def insert_moves(chain, lift: float, q_in, spec: ShelfSpec):
    """Return armB's joint paths from the book slid into the slot (``q_in``) and their lengths [m].

    The paths are: set down, back off, push the spine (fingers closed), out. The fingers back off until their
    tips clear the spine, or closing them pinches its edge; then the closed fingertips, FINGERTIP ahead of the
    TCP, push until they are 2 mm behind the spine line.
    """
    arm = raised(chain, lift)
    down = line_path(chain, lift, q_in, (0.0, 0.0, -INSERT_HOVER - 0.001), step=0.001)
    back_off = TOP_GRIP_DEPTH + FINGERTIP + SPINE_CLEAR
    off = line_path(chain, lift, down[-1], (back_off, 0.0, 0.0))
    push_x = -(spec.standoff + spec.spine_inset) - 0.002 + FINGERTIP
    dx = push_x - arm.tcp_pose(off[-1])[0][0]
    push = line_path(chain, lift, off[-1], (dx, 0.0, 0.0), step=0.002)
    out = line_path(chain, lift, push[-1], (0.10, 0.0, 0.0))
    return (down, off, push, out), (INSERT_HOVER, back_off, abs(dx), 0.10)


def wedge_grip(chains, body, spec: ShelfSpec, level: int, slot_y: float, env, lift=None, push_sign=-1.0, arm="armA"):
    """Return armA's wedge grip into the slot centre that can push ``push_sign`` * PUSH along y.

    Args:
        chains: {arm: chain at lift 0}.
        body: Robot collision points.
        spec: Bookcase.
        level: Board index.
        slot_y: Robot-frame y of the slot centre [m].
        env: Room tree (robot frame), or None.
        lift: Lift position to solve at, or None for any.
        push_sign: -1 pushes towards -y (armA's side).
        arm: The pushing arm.
    """
    from isaaclab_arena_examples.library.mobile_dual_arm.reach import check_path, rest_points

    chain = chains[arm]
    z = spec.levels[level] + WEDGE.grip_height
    other = rest_points(body, chains, ARMS[1 - ARMS.index(arm)])

    def pushable(g):
        try:
            push, _, _ = spread_moves(chain, g.lift, g.path[-1], push_sign)
        except PlanningError:
            return False
        # the room has no books in it: this keeps the wedge off the side panel and the boards while it pushes
        return not check_path(body, chain, g.lift, push[::2], other, env)[1]

    kwargs = {} if lift is None else dict(rel_preference=_rel(chain, z, lift))
    x = -(spec.standoff + spec.spine_inset + WEDGE_DEPTH)
    return solve_grip(chain, body, slot_y, z, spec, other, env, tools=(WEDGE,), x=x, validate=pushable, **kwargs)


def insert_grip(chains, body, spec: ShelfSpec, level: int, slot_y: float, env, lift=None, arm="armB"):
    """Return armB's insertion grip (TOP_GRIP, the straight slide into the slot) that can also set the book down.

    Args:
        chains: {arm: chain at lift 0}.
        body: Robot collision points.
        spec: Bookcase.
        level: Board index.
        slot_y: Robot-frame y of the book's centre in the slot [m].
        env: Room tree (robot frame), or None.
        lift: Lift position to solve at, or None for any.
        arm: The shelving arm.
    """
    from isaaclab_arena_examples.library.mobile_dual_arm.reach import rest_points

    chain = chains[arm]
    z = spec.levels[level] + TOP_GRIP.grip_height + INSERT_HOVER
    other = rest_points(body, chains, ARMS[1 - ARMS.index(arm)])

    def settable(g):
        try:
            insert_moves(chain, g.lift, g.path[-1], spec)
            return True
        except PlanningError:
            return False

    kwargs = {} if lift is None else dict(rel_preference=_rel(chain, z, lift))
    x = -(spec.standoff + spec.spine_inset + TOP_GRIP_DEPTH)
    return solve_grip(
        chain,
        body,
        slot_y,
        z,
        spec,
        other,
        env,
        tools=(TOP_GRIP,),
        x=x,
        approach=INSERT_APPROACH,
        validate=settable,
        **kwargs,
    )


def work_lift(chains, body, spec: ShelfSpec, level: int, spread_y: float, insert_y: float, env_spread, env_insert):
    """Return the highest lift position at which armA can open the slot and armB can shelve the book.

    The lift then stays there from the spread to the end, so it moves once for the whole job at the bookcase.

    Args:
        chains: {arm: chain at lift 0}.
        body: Robot collision points.
        spec: Bookcase.
        level: Board index.
        spread_y: Robot-frame y of the slot at the spread stop [m].
        insert_y: Robot-frame y of the book in the slot at the insertion stop [m].
        env_spread: Room tree at the spread stop, or None.
        env_insert: Room tree at the insertion stop, or None.
    """
    for lift in _lifts(*LIFT_RANGE):
        try:
            insert_grip(chains, body, spec, level, insert_y, env_insert, lift=lift)
            wedge_grip(chains, body, spec, level, spread_y, env_spread, lift=lift)
            return float(lift)
        except PlanningError:
            continue
    raise PlanningError(f"no lift serves both the spread at y={spread_y:.2f} and the insertion at y={insert_y:.2f}")


def plan_spread(chains, body, spec: ShelfSpec, level: int, slot_y: float, env, push_sign: float, lift, q0, fingers):
    """Plan armA's wedge at lift ``lift``: into the slot centre, push ``push_sign`` * PUSH along y, back out.

    armB keeps its pose (holding the book) and the lift stays put.

    Args:
        chains: {arm: chain at lift 0}.
        body: Robot collision points.
        spec: Bookcase.
        level: Board index.
        slot_y: Robot-frame y of the slot centre [m].
        env: Room tree (robot frame), or None.
        push_sign: -1 pushes towards -y (armA's side).
        lift: Lift position (from ``work_lift``) [m].
        q0: {arm: joints} at the start.
        fingers: {arm: finger target} at the start.
    """
    arm = "armA"
    grip = wedge_grip(chains, body, spec, level, slot_y, env, lift=lift, push_sign=push_sign)
    plan = Plan(q0, lift=lift, fingers=fingers)
    plan.joint_move(arm, grip.path[0], "a_reach", hold=0.2)
    plan.line(arm, grip.path, "a_wedge_in", length=0.12)
    push, back, out = spread_moves(chains[arm], lift, plan.q[arm], push_sign)
    plan.line(arm, push, "a_push", speed=0.02, length=PUSH, hold=0.4)
    plan.line(arm, back, "a_release", speed=0.02, length=0.004)
    plan.line(arm, out, "a_wedge_out", length=0.12)
    plan.joint_move(arm, np.zeros(6), "a_rest", hold=0.2)
    meta = dict(
        arm=arm, lift=lift, tcp=grip.target.tolist(), clearance_mm=grip.clearance * 1000, push_m=push_sign * PUSH
    )
    return StepPlan(plan, meta)


def plan_pick(
    chains, body, spec: ShelfSpec, level: int, lift_work: float, lift0: float, env, hold_y: float, arm="armB"
):
    """Plan armB: take the book out of the truck, swing it to beside armB, then lower the lift to ``lift_work``.

    armB turns round over the deck at the lift position nearest ``lift_work`` that serves it, comes down onto the
    book's top along its spine, draws it straight out of the row, straightens it and swings it to the front with
    the tool level (the book stays upright and only turns about the vertical), rising at most 30 mm above the
    higher of its two ends. There it holds the book at the insertion height of ``lift_work``, to which the lift
    then moves: the lift moves twice in all.

    Args:
        chains: {arm: chain at lift 0}.
        body: Robot collision points.
        spec: Bookcase.
        level: Board index of the slot.
        lift_work: Lift position for the work at the bookcase (``work_lift``) [m].
        lift0: Lift position at the start [m].
        env: Room tree (robot frame) at this stop, or None.
        hold_y: Robot-frame y of the book in the slot at the insertion stop [m]: armB holds it just behind there.
        arm: The shelving arm.
    """
    from isaaclab_arena_examples.library.mobile_dual_arm.reach import rest_points

    chain = chains[arm]
    other = rest_points(body, chains, ARMS[1 - ARMS.index(arm)])
    tcp, rot = truck_grip_pose()
    up = book_truck.up()
    parts_only = book_truck.tree(BOOK, with_target=False, with_books=False)
    neighbours = book_truck.tree(BOOK, with_target=False)
    hold_z = spec.levels[level] + TOP_GRIP.grip_height + INSERT_HOVER  # robot frame at lift_work
    reasons = []
    # nearest the work position first: the lift then travels least and the book barely rises in the swing
    for lift in sorted(_lifts(*LIFT_RANGE), key=lambda v: abs(v - lift_work)):
        try:
            grip = solve_grip(
                chain,
                body,
                tcp[1],
                tcp[2],
                spec,
                other,
                parts_only,
                tools=(TRUCK_GRIP,),
                x=tcp[0],
                approach=TRUCK_APPROACH,
                direction=up,
                rel_preference=_rel(chain, tcp[2], lift),
                seeds=16,
            )
            pull = line_path(chain, lift, grip.path[-1], PULL * up)
            p_out = raised(chain, lift).tcp_pose(pull[-1])[0]
            straight = _level_ik(chain, lift, p_out, pull[-1])
            held = held_book_points(raised(chain, lift).tcp_pose(grip.path[-1]))
            # the hold pose rides down with the lift afterwards: at this lift it is that much higher
            goal_z = hold_z + lift - lift_work
            top = max(p_out[2], goal_z) + 0.03
            carry = LevelPathChecker(
                chain, body, other, static=_merge_trees(neighbours, env), held=held, fingers=BOOK[1] / 2, max_tcp_z=top
            )
            if not all(carry.clear_q(pull[-1] + u * (straight - pull[-1]), lift) for u in np.linspace(0, 1, 8)):
                raise PlanningError("the book hits the truck while straightening")
            reach = LevelPathChecker(
                chain, body, other, static=_merge_trees(book_truck.tree(BOOK, True), env), fingers=FINGER_OPEN_BOOK
            )
            pre = _level_ik(chain, lift, raised(chain, lift).tcp_pose(grip.path[0])[0] + 0.03 * up, grip.path[0])
            if not all(reach.clear_q(pre + u * (grip.path[0] - pre), lift) for u in np.linspace(0, 1, 6)):
                raise PlanningError("the hand hits the truck tipping onto the book")
            # the book's way down with the lift, beside the robot
            goals = [
                g
                for g in hold_goals(chain, lift, hold_y, goal_z)
                if all(carry.clear_q(level_joints(g)[0], lift + u * (lift_work - lift)) for u in np.linspace(0, 1, 6))
            ]
            if not goals:
                raise PlanningError("no hold pose beside armB clear all the way down")
            swing = level_path(carry, level_config(straight, lift), goals, iters=2000, fixed_lift=True)
            reach_path = level_path(
                reach, level_config(np.zeros(6), lift), [level_config(pre, lift)], iters=2000, fixed_lift=True
            )
            break
        except PlanningError as e:
            reasons.append(f"lift {lift:.2f}: {e}")
            if "level path" in str(e) or "hits" in str(e):
                print(f"[plan_pick] {reasons[-1]}", flush=True)
    else:
        raise PlanningError(f"{arm}: no way to take the book out of the truck ({'; '.join(reasons)})")

    closed = BOOK[1] / 2 - BOOK_SQUEEZE
    plan = Plan(lift=lift0)
    plan.move_lift(lift, "b_lift_to_truck")
    add_level_path(plan, arm, reach_path, "b_reach_truck", speed_deg=45.0, fingers={arm: FINGER_OPEN_BOOK}, end=pre)
    plan.joint_move(arm, grip.path[0], "b_tip_onto_book", hold=0.2)
    plan.line(arm, grip.path, "b_approach_book", speed=0.04, length=TRUCK_APPROACH)
    plan.add("b_grip", 0.6, fingers={arm: closed}, hold=0.4)
    plan.line(arm, pull, "b_pull", speed=0.05, length=PULL, hold=0.3)
    plan.joint_move(arm, straight, "b_straighten", speed_deg=15.0, hold=0.3)
    add_level_path(plan, arm, swing, "b_swing", speed_deg=20.0, hold=0.3)
    plan.move_lift(lift_work, "b_lift_to_work")
    meta = dict(
        arm=arm,
        lift_truck=lift,
        lift_work=lift_work,
        grip_tcp=tcp.tolist(),
        clearance_mm=grip.clearance * 1000,
        swing_waypoints=len(swing),
        swing_top_m=float(top),
        collision_checks=carry.checks + reach.checks,
    )
    paths = dict(
        lift=float(lift), reach=reach_path, pre=pre, approach=grip.path, pull=pull, straight=straight, swing=swing
    )
    return StepPlan(plan, meta, paths)


def plan_return(chains, body, spec: ShelfSpec, level: int, book_r, env, lift, q0, fingers, pick: StepPlan, hole_dy=0.0):
    """Plan armB taking the shelved book back out of the bookcase and putting it back into its place in the truck.

    The reverse of the shelving: armB slides its open fingers over the book's top, grips it, lifts it off the
    board, draws it out of the row and carries it to where it held it before the spread; the lift goes back to the
    truck's position and armB swings the book round and lowers it into its gap in the truck along the pick's own
    paths, then lets go and returns to rest.

    Args:
        chains: {arm: chain at lift 0}.
        body: Robot collision points.
        spec: Bookcase (with the measured standoff).
        level: Board index.
        book_r: Robot-frame (spine x, centre y) of the shelved book, as measured [m].
        env: Room tree (robot frame), or None.
        lift: Lift position now (the work position) [m].
        q0: {arm: joints} at the start.
        fingers: {arm: finger target} at the start.
        pick: The pick's plan (``plan_pick``), whose paths are reused backwards.
        hole_dy: How far the gap in the truck has moved along y since the pick, as measured [m].
    """
    from isaaclab_arena_examples.library.mobile_dual_arm.reach import check_path, rest_points

    arm = "armB"
    chain = chains[arm]
    other = rest_points(body, chains, "armA")
    p = pick.paths
    x = book_r[0] - TOP_GRIP_DEPTH
    z = spec.levels[level] + TOP_GRIP.grip_height

    def liftable(g):
        try:
            up = line_path(chain, g.lift, g.path[-1], (0.0, 0.0, INSERT_HOVER), step=0.002)
            line_path(chain, g.lift, up[-1], (INSERT_APPROACH, 0.0, 0.0))
            return True
        except PlanningError:
            return False

    grip = solve_grip(
        chain,
        body,
        float(book_r[1]),
        z,
        spec,
        other,
        env,
        tools=(TOP_GRIP,),
        x=x,
        approach=RETRIEVE_APPROACH,
        validate=liftable,
        rel_preference=_rel(chain, z, lift),
    )
    up = line_path(chain, lift, grip.path[-1], (0.0, 0.0, INSERT_HOVER), step=0.002)
    out = line_path(chain, lift, up[-1], (INSERT_APPROACH, 0.0, 0.0))
    q_hold, _ = level_joints(p["swing"][-1])
    p_out = raised(chain, lift).tcp_pose(out[-1])[0]
    p_hold = raised(chain, lift).tcp_pose(q_hold)[0]
    try:
        back = line_path(chain, lift, out[-1], p_hold - p_out)
    except PlanningError:
        back = waypoint_path(chain, lift, out[-1], p_hold - p_out)
    if np.abs(back[-1] - q_hold).max() > 0.05:
        raise PlanningError(f"{arm}: the carry back ends on another IK branch than the hold pose")
    gap, reason = check_path(body, chain, lift, grip.path, other, env)
    if reason:
        raise PlanningError(f"{arm}: the reach over the book is blocked ({reason})")
    # down into the gap in the truck: the reverse of the pull, shifted to where the gap is now
    lift_truck = p["lift"]
    target = raised(chain, lift_truck).tcp_pose(p["approach"][-1])[0] + np.array([0.0, hole_dy, 0.0])
    p_top = raised(chain, lift_truck).tcp_pose(p["pull"][-1])[0]
    down = line_path(chain, lift_truck, p["pull"][-1], target - p_top)
    away = line_path(chain, lift_truck, down[-1], TRUCK_APPROACH * book_truck.up())

    closed = BOOK[1] / 2 - BOOK_SQUEEZE
    plan = Plan(q0, lift=lift, fingers=fingers)
    plan.joint_move(arm, grip.path[0], "r_reach", fingers={arm: FINGER_OPEN_BOOK}, hold=0.2)
    plan.line(arm, grip.path, "r_over_book", speed=0.03, length=RETRIEVE_APPROACH)
    plan.add("r_grip", 0.6, fingers={arm: closed}, hold=0.4)
    plan.line(arm, up, "r_lift_book", speed=0.01, length=INSERT_HOVER, hold=0.2)
    plan.line(arm, out, "r_draw_out", speed=0.04, length=INSERT_APPROACH, hold=0.2)
    plan.line(arm, back, "r_carry_back", speed=0.05, length=float(np.linalg.norm(p_hold - p_out)))
    plan.joint_move(arm, q_hold, "r_hold", hold=0.3)
    plan.move_lift(lift_truck, "r_lift_to_truck")
    add_level_path(plan, arm, p["swing"][::-1], "r_swing", speed_deg=20.0, hold=0.3)
    plan.joint_move(arm, p["pull"][-1], "r_tilt", speed_deg=15.0, hold=0.3)
    plan.line(arm, down, "r_lower_into_truck", speed=0.03, length=float(np.linalg.norm(target - p_top)), hold=0.3)
    plan.add("r_release", 0.6, fingers={arm: FINGER_OPEN_BOOK}, hold=0.3)
    plan.line(arm, away, "r_away", speed=0.04, length=TRUCK_APPROACH)
    plan.joint_move(arm, p["pre"], "r_tip_back")
    add_level_path(plan, arm, p["reach"][::-1], "r_rest", speed_deg=45.0, fingers={arm: 0.0}, end=np.zeros(6))
    meta = dict(arm=arm, tcp=[x, float(book_r[1]), z], clearance_mm=min(grip.clearance, gap) * 1000, hole_dy=hole_dy)
    return StepPlan(plan, meta)


def _level_ik(chain, lift: float, p, seed) -> np.ndarray:
    """Return armB's joints with the tool level and turned round (REAR_LEVEL) at TCP ``p``, near ``seed``."""
    arm = raised(chain, lift)
    for s in (seed, np.radians([135.0, -60.0, -60.0, 0.0, 0.0, 0.0]), np.radians([135.0, -90.0, -90.0, 0.0, 0.0, 0.0])):
        q = arm.ik(p, REAR_LEVEL.rotation, [s])
        # the same tool pose also has wrist-flipped solutions off the level manifold
        if q is not None and abs(q[1] - q[2] - q[3]) < 1e-2 and abs(q[5]) < 1e-2:
            q[3], q[5] = q[1] - q[2], 0.0
            return q
    raise PlanningError(f"no level pose at {np.round(p, 3)}")


def hold_goals(chain, lift: float, y: float, z: float) -> list[np.ndarray]:
    """Return level-tool configurations of armB holding the book at TCP height ``z`` behind insertion y ``y`` (HOLD)."""
    seeds = [
        np.zeros(6),
        np.radians([0.0, -60.0, -60.0, 0.0, 0.0, 0.0]),
        np.radians([0.0, -90.0, -90.0, 0.0, 0.0, 0.0]),
    ]
    arm = raised(chain, lift)
    out = []
    for x in HOLD["x"]:
        for dy in HOLD["dy"]:
            q = arm.ik((x, y + dy, z), TOP_GRIP.rotation, seeds)
            # the same tool pose also has wrist-flipped solutions off the level manifold
            if q is not None and abs(q[1] - q[2] - q[3]) < 1e-2 and abs(q[5]) < 1e-2:
                out.append(level_config(q, lift))
    return out


def plan_insert(chains, body, spec: ShelfSpec, level: int, slot_y: float, env, lift, q0, fingers, arm="armB"):
    """Plan armB at lift ``lift``: carry the held book to the slot, slide it in, set it down and push it flush.

    Args:
        chains: {arm: chain at lift 0}.
        body: Robot collision points.
        spec: Bookcase.
        level: Board index.
        slot_y: Robot-frame y of the slot centre (as measured after the spread) [m].
        env: Room tree (robot frame), or None.
        lift: Lift position (from ``work_lift``) [m].
        q0: {arm: joints} at the start (armB holding the book).
        fingers: {arm: finger target} at the start.
        arm: The shelving arm.
    """
    from isaaclab_arena_examples.library.mobile_dual_arm.reach import check_path, rest_points

    chain = chains[arm]
    insert = insert_grip(chains, body, spec, level, slot_y, env, lift=lift)
    plan = Plan(q0, lift=lift, fingers=fingers)
    start = raised(chain, lift).tcp_pose(insert.path[0])[0]
    p_now = raised(chain, lift).tcp_pose(plan.q[arm])[0]
    try:
        carry = line_path(chain, lift, plan.q[arm], start - p_now)
    except PlanningError:
        carry = waypoint_path(chain, lift, plan.q[arm], start - p_now)
    # slide in from where the carry ends (the grip's own path may be on another IK branch), as checked for the grip
    end = raised(chain, lift).tcp_pose(insert.path[-1])[0]
    path = line_path(chain, lift, carry[-1], end - start)
    other = rest_points(body, chains, ARMS[1 - ARMS.index(arm)], plan.q[ARMS[1 - ARMS.index(arm)]])
    gap, reason = check_path(body, chain, lift, path[::4], other, env)
    if reason:
        raise PlanningError(f"{arm}: the slide in from the carry is blocked ({reason})")
    insert_moves(chain, lift, path[-1], spec)
    plan.line(arm, carry, "b_carry", speed=0.05, length=float(np.linalg.norm(start - p_now)), hold=0.5)
    plan.line(arm, path, "b_insert", speed=0.04, length=INSERT_APPROACH)
    (down, off, push, out), (l_down, l_off, l_push, l_out) = insert_moves(chain, lift, plan.q[arm], spec)
    plan.line(arm, down, "b_set_down", speed=0.01, length=l_down, hold=0.3)
    plan.add("b_release", 0.6, fingers={arm: FINGER_OPEN_BOOK}, hold=0.2)
    plan.line(arm, off, "b_back_off", length=l_off)
    plan.add("b_close", 0.5, fingers={arm: 0.0})
    plan.line(arm, push, "b_push_spine", speed=0.03, length=l_push, hold=0.3)
    plan.line(arm, out, "b_out", length=l_out)
    plan.joint_move(arm, np.zeros(6), "b_rest", hold=0.5)
    meta = dict(arm=arm, lift=lift, tcp=insert.target.tolist(), clearance_mm=min(insert.clearance, gap) * 1000)
    return StepPlan(plan, meta)


def slot_from_books(spec: ShelfSpec, book_poses: dict, pose, slot_y_world: float, width: float = 0.12):
    """Return the robot-frame y of the free slot's centre and its width, from the row books' poses.

    Args:
        spec: Bookcase.
        book_poses: {name: (center (3,), thickness)} of the books on the working level, world frame.
        pose: Robot pose (x, y, yaw).
        slot_y_world: Nominal world y of the slot.
        width: Only books within this distance of the nominal slot count [m].
    """
    lo, hi = -np.inf, np.inf
    for centre, thickness in book_poses.values():
        y = centre[1]
        if abs(y - slot_y_world) > width:
            continue
        if y < slot_y_world:
            lo = max(lo, y + thickness / 2)
        else:
            hi = min(hi, y - thickness / 2)
    assert np.isfinite(lo) and np.isfinite(hi), "no books on both sides of the slot"
    centre_w = (lo + hi) / 2
    c = to_robot(np.array([SHELF_FRONT_X, centre_w, 0.0]), pose)
    return float(c[1]), float(hi - lo), float(centre_w)
