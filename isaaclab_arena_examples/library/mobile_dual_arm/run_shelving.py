# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Shelve a book in the S1 library with the two-wheeled dual-arm robot, with PhysX, and record it.

The robot starts at the reception counter with its books packed in a slanted book truck on its top deck (behind
the mast) and drives to the working bookcase on its two wheels (wheel speeds from a path-tracking controller; the
casters follow freely). At the bookcase armB turns round, draws the book to shelve out of the truck, swings it
upright to beside itself and holds it; the lift moves to the one position for the rest of the job. armA opens the
narrow slot with its gripper turned into a wedge; the robot rolls along the bookcase until the slot is in front of
armB, which slides the book into the slot and pushes the spine flush. The lift moves twice in all. The books (in
the truck and on the shelf) are held and moved only by contact. Arm motions are planned at each stop from the
measured robot pose and, for the insertion, the measured slot.

The bookcase is a parameter (``--shelf-width``, ``--shelf-levels``, ...; see ``shelf.add_shelf_args``).
Writes ``result.json`` and ``states.npz``; ``--video`` renders afterwards ``shelving.mp4``: the overview (a wide
camera high across the aisle that turns to follow the robot) above the robot's three cameras (armA wrist, chest,
armB wrist).

    python -m isaaclab_arena_examples.library.mobile_dual_arm.run_shelving --output-dir outputs/mobile-dual-arm-shelving --video
"""

from __future__ import annotations

import argparse
import json
import numpy as np
import subprocess
import sys
from pathlib import Path

from isaaclab_arena_examples.library.mobile_dual_arm.runner import TrackView
from isaaclab_arena_examples.library.mobile_dual_arm.shelf import WORK_YAW, add_shelf_args, shelf_from_args

OVERVIEW = TrackView(
    eye=(-2.2, 0.0, 2.5),
    target=(0.6, -0.3, 0.6),
    follow=0.55,
    intrinsics=dict(width=1920, height=1080, fx=806.0, fy=806.0),
    size=(1920, 1080),
)
"""Wide camera (100 degrees across) high above the shelves across the aisle from the working bookcase, turning
to keep the robot in view (towards the reception at the start, square on to the bookcase at the end)."""
ROBOT_CAMERAS = ["wrist_armA", "chest", "wrist_armB"]
"""The robot's cameras left to right as the robot sees them: armA's wrist (robot -Y), the chest, armB's wrist."""


def parse_args(argv=None):
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/mobile-dual-arm-shelving"))
    parser.add_argument("--level", type=int, default=2, help="Board index of the slot, bottom first.")
    parser.add_argument("--slot-y", type=float, default=None, help="World y of the slot (default: bookcase centre).")
    parser.add_argument("--spread-y", type=float, default=-0.25, help="Robot-frame y of the slot while armA opens it.")
    parser.add_argument("--insert-y", type=float, default=0.25, help="Robot-frame y of the slot while armB shelves.")
    parser.add_argument("--no-route", action="store_true", help="Start at the bookcase instead of the reception.")
    parser.add_argument(
        "--no-return", action="store_true", help="Stop after shelving (default: take the book back to the truck)."
    )
    parser.add_argument("--dt", type=float, default=1 / 240)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--size", type=int, nargs=2, default=(640, 480), metavar=("W", "H"))
    parser.add_argument("--video", action="store_true", help="Render the videos after the physics run.")
    parser.add_argument("--render", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--max-frames", type=int, default=None, help="Render only this many frames (as PNG too).")
    add_shelf_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args(argv)
    args.enable_cameras = args.render
    return args


def scenario(args):
    """Return the bookcase, the slot, the books, the dynamic book names and the start and stop poses."""
    from isaaclab_arena_examples.library.mobile_dual_arm.demo_plan import (
        NEIGHBOR_MAX,
        SLOT_WIDTH,
        START_POSE,
        stop_pose,
    )
    from isaaclab_arena_examples.library.mobile_dual_arm.shelf import stocked_row

    spec = shelf_from_args(args)
    assert 0 <= args.level < len(spec.levels), f"--level must be below {len(spec.levels)}"
    slot_y = spec.center_y if args.slot_y is None else args.slot_y
    # free space at the end of the row for the books armA pushes: 12 cm, less when the slot is near that panel
    end_free = min(0.12, max(0.045, spec.span[1] - (slot_y + SLOT_WIDTH / 2) - 0.06))
    row = stocked_row(
        spec, args.level, gaps={slot_y: SLOT_WIDTH}, fill=1 - end_free / spec.width, start=1, max_height=NEIGHBOR_MAX
    )
    # armA pushes the books on its side; it stands on the robot's -y side, which is the world's +y side here
    dynamic = {b.name for b in row if b.center[1] > slot_y - 0.12}
    books = list(row)
    for level in range(len(spec.levels)):
        if level != args.level:
            books += stocked_row(spec, level, fill=0.9, start=3 * level)
    spread_stop = stop_pose(spec, slot_y, args.spread_y)
    insert_stop = stop_pose(spec, slot_y, args.insert_y)
    start = spread_stop if args.no_route else START_POSE
    return spec, slot_y, books, row, dynamic, start, spread_stop, insert_stop


def truck_world(pose):
    """Return the truck's plates as (name, size, centre, xyzw quaternion) and its books as (book, centre, quaternion),
    in the world for a robot pose."""
    from scipy.spatial.transform import Rotation

    from isaaclab_arena_examples.library.mobile_dual_arm import book_truck
    from isaaclab_arena_examples.library.mobile_dual_arm.demo_plan import BOOK
    from isaaclab_arena_examples.library.mobile_dual_arm.shelf import to_world

    turn = Rotation.from_euler("z", pose[2])
    parts = [(n, s, to_world(np.array(c), pose), (turn * r).as_quat()) for n, s, c, r in book_truck.parts()]
    q = (turn * book_truck.book_rotation()).as_quat()
    books = [(b, to_world(b.center, pose), q) for b in book_truck.books(BOOK)]
    return parts, books


TRUCK_COLOR = (0.55, 0.38, 0.22)
"""Wood colour of the book truck."""
TRUCK_BOOK_COLORS = ((0.20, 0.32, 0.55), (0.55, 0.20, 0.20), (0.25, 0.45, 0.30), (0.60, 0.50, 0.25), (0.40, 0.30, 0.50))
"""Colours of the books in the truck, cycled (the book to shelve has its own)."""
SHELVED_COLOR = (0.80, 0.62, 0.18)


def book_color(name: str):
    return SHELVED_COLOR if name == "Shelved" else TRUCK_BOOK_COLORS[int(name[5:]) % len(TRUCK_BOOK_COLORS)]


def spawn_truck(stage, pose, robot_path="/World/Robot", path="/World/Truck"):
    """Spawn the truck as one rigid body welded to the robot's base link (call before ``sim.reset()``)."""
    import isaaclab.sim as sim_utils
    from pxr import Gf, UsdGeom, UsdPhysics

    from isaaclab_arena_examples.library.mobile_dual_arm import book_truck
    from isaaclab_arena_examples.library.mobile_dual_arm.sim_scene import _cuboid, yaw_quat

    root = UsdGeom.Xform.Define(stage, path)
    x, y, yaw = pose
    qx, qy, qz, qw = yaw_quat(yaw)
    xf = UsdGeom.Xformable(root)
    xf.AddTranslateOp().Set(Gf.Vec3d(float(x), float(y), 0.002))
    xf.AddOrientOp().Set(Gf.Quatf(qw, qx, qy, qz))
    for name, size, centre, rot in book_truck.parts():
        cfg = _cuboid(sim_utils, size, TRUCK_COLOR, friction=(0.6, 0.5))
        cfg.func(
            f"{path}/{name}",
            cfg,
            translation=tuple(float(c) for c in centre),
            orientation=tuple(float(c) for c in rot.as_quat()),
        )
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(1.5)
    joint = UsdPhysics.FixedJoint.Define(stage, f"{path}/weld")
    joint.CreateBody0Rel().SetTargets([f"{robot_path}/base"])
    joint.CreateBody1Rel().SetTargets([path])
    joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, -0.1))  # the base link origin is 0.1 m above the robot floor
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    joint.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
    joint.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))


def truck_book_objects(pose):
    """Return {name: RigidObject} of the truck's books (the one to shelve is ``Shelved``) at robot pose ``pose``."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg

    from isaaclab_arena_examples.library.mobile_dual_arm.sim_scene import BOOK_DENSITY, _cuboid

    out = {}
    for b, centre, q in truck_world(pose)[1]:
        cfg = RigidObjectCfg(
            prim_path=f"/World/Books/{b.name}",
            spawn=_cuboid(sim_utils, b.size, book_color(b.name), mass=BOOK_DENSITY * float(np.prod(b.size))),
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(map(float, centre)), rot=tuple(map(float, q))),
        )
        out[b.name] = RigidObject(cfg)
    return out


class PathTracker:
    """Wheel speeds that follow minimum-jerk legs (Kanayama's tracking law; the robot drives along its +Y)."""

    def __init__(self, kx=2.0, ky=12.0, kth=5.0, max_v=0.45, max_w=1.2):
        self.kx, self.ky, self.kth, self.max_v, self.max_w = kx, ky, kth, max_v, max_w

    def command(self, ref, ref_vel, pose):
        """Return (v along +Y, yaw rate) to track ``ref`` (x, y, yaw) with velocity ``ref_vel`` from ``pose``."""
        x, y, yaw = pose
        heading = yaw + np.pi / 2  # +Y of the robot
        dx, dy = ref[0] - x, ref[1] - y
        ex = np.cos(heading) * dx + np.sin(heading) * dy  # along the drive direction
        ey = -np.sin(heading) * dx + np.cos(heading) * dy  # to the left of it
        eth = (ref[2] - yaw + np.pi) % (2 * np.pi) - np.pi
        h_ref = ref[2] + np.pi / 2
        v_ref = np.cos(h_ref) * ref_vel[0] + np.sin(h_ref) * ref_vel[1]
        w_ref = ref_vel[2]
        v = v_ref * np.cos(eth) + self.kx * ex
        # |v_ref| on the heading term keeps the law stable when the leg drives backwards
        w = (
            w_ref
            + v_ref * self.ky * ey
            + abs(v_ref) * self.kth * np.sin(eth)
            + 2.0 * self.kth * eth * (abs(v_ref) < 0.02)
        )
        return float(np.clip(v, -self.max_v, self.max_v)), float(np.clip(w, -self.max_w, self.max_w)), (ex, ey, eth)


def drive(runner, legs, book_in_robot, settle: float = 1.0):
    """Drive the axle legs with the wheels and return the travel record (robot origin poses)."""
    from isaaclab_arena_examples.library.mobile_dual_arm.demo_plan import axle_pose, origin_pose
    from isaaclab_arena_examples.library.mobile_dual_arm.robot import wheel_rates

    tracker = PathTracker()
    lags, slips, leg_end = [], [], []
    start_book = book_in_robot()
    for leg in legs:
        print(f"[shelving] {leg.name} {leg.duration:.1f}s", flush=True)
        runner.phase = leg.name
        n = max(1, int(round(leg.duration / runner.dt)))
        for k in range(n + int(settle / runner.dt) * (leg is legs[-1])):
            ref, vel = leg.state(min(leg.duration, (k + 1) * runner.dt))
            if k >= n:
                vel = np.zeros(3)
            pose = axle_pose(runner.base_pose())
            v, w, err = tracker.command(ref, vel, pose)
            runner.drive(wheel_rates(v, w))
            runner.step()
            lags.append(float(np.hypot(err[0], err[1])))
            slips.append(float(np.linalg.norm(book_in_robot() - start_book)))
        pose = runner.base_pose()
        leg_end.append(dict(leg=leg.name, pose=list(pose), target=list(origin_pose(leg.end))))
        print(f"[shelving]   ended at {np.round(pose, 3)} (target {np.round(origin_pose(leg.end), 3)})", flush=True)
    runner.drive((0.0, 0.0))
    runner.wait(0.5)
    runner.park()
    runner.wait(0.3)
    final = runner.base_pose()
    target = origin_pose(legs[-1].end)
    yaw_err = (final[2] - target[2] + np.pi) % (2 * np.pi) - np.pi
    return dict(
        legs=leg_end,
        max_tracking_error_mm=max(lags) * 1000,
        max_book_shift_in_truck_mm=max(slips) * 1000,
        arrival_error_mm=float(np.hypot(final[0] - target[0], final[1] - target[1])) * 1000,
        arrival_yaw_error_deg=float(np.degrees(abs(yaw_err))),
        final_pose=list(final),
    )


def take_back(
    runner,
    chains,
    body,
    spec,
    level,
    env,
    lift,
    insert,
    pick,
    book_in_robot,
    shelf_names,
    truck_names,
    shelved_start,
    meta,
    plan_return,
    segment_clearance,
):
    """Take the shelved book back out with armB, put it back into its gap in the truck and return the checks."""
    from scipy.spatial.transform import Rotation

    from isaaclab_arena_examples.library.mobile_dual_arm import book_truck
    from isaaclab_arena_examples.library.mobile_dual_arm.demo_plan import BOOK
    from isaaclab_arena_examples.library.mobile_dual_arm.shelf import to_robot

    pose = runner.base_pose()
    book = runner.book_pose("Shelved")
    spine = book[:3] + Rotation.from_quat(book[3:7]).apply([BOOK[0] / 2, 0.0, 0.0])
    book_r = (to_robot(spine, pose)[0], to_robot(book[:3], pose)[1])
    # the gap in the truck, between the book's two neighbours, as they stand now
    planned = {b.name: b for b in book_truck.books(BOOK)}
    lo = max((b for b in planned.values() if b.y < book_truck.TARGET_Y), key=lambda b: b.y)
    hi = min((b for b in planned.values() if b.y > book_truck.TARGET_Y), key=lambda b: b.y)
    gap = (book_in_robot(lo.name)[1] + lo.size[1] / 2 + book_in_robot(hi.name)[1] - hi.size[1] / 2) / 2
    hole_dy = float(gap - book_truck.TARGET_Y)
    print(f"[shelving] book at spine x {book_r[0]:.3f}, y {book_r[1]:.3f}; truck gap moved {hole_dy * 1000:.1f} mm")
    step = plan_return(
        chains, body, spec, level, book_r, env, lift, dict(insert.plan.q), dict(insert.plan.f), pick, hole_dy
    )
    meta["return"] = step.meta | dict(
        clearance=segment_clearance(
            body, chains, step.plan, env, skip_env=("r_over_book", "r_grip", "r_lift_book", "r_draw_out")
        )
    )
    holds = []

    def watch():
        if runner.phase.startswith(("r_lift_book", "r_draw_out", "r_carry_back", "r_hold", "r_lift_to", "r_swing")):
            tp, tr = runner.tcp_w("armB")
            holds.append(tr.T @ (runner.book_pose("Shelved")[:3] - tp))

    shelf_before = {n: runner.book_pose(n)[:3] for n in shelf_names}
    truck_before = {n: book_in_robot(n) for n in truck_names}
    for seg in step.plan.segments:
        print(f"[shelving] {seg.name} {seg.duration + seg.hold:.1f}s", flush=True)
        runner.run_segment(seg, watch)
    runner.wait(1.0, "returned")
    final = runner.book_pose("Shelved")
    lean = book_truck.up()
    # the book's up axis in the robot frame against the truck's lean
    up_r = to_robot(Rotation.from_quat(final[3:7]).apply([0.0, 0.0, 1.0]) + np.array([pose[0], pose[1], 0.0]), pose)
    hold = np.array(holds)
    return {
        "return_book_off_truck_place_mm": float(np.linalg.norm(book_in_robot("Shelved") - shelved_start)) * 1000,
        "return_book_tilt_off_lean_deg": float(np.degrees(np.arccos(np.clip(up_r @ lean, -1, 1)))),
        "return_hand_slip_mm": float(np.linalg.norm(hold - hold[0], axis=1).max()) * 1000 if len(hold) else None,
        "return_shelf_neighbor_motion_mm": max(
            float(np.linalg.norm(runner.book_pose(n)[:3] - shelf_before[n])) * 1000 for n in shelf_names
        ),
        "return_truck_neighbor_motion_mm": max(
            float(np.linalg.norm(book_in_robot(n) - truck_before[n])) * 1000 for n in truck_names
        ),
        "return_plan_min_body_gap_mm": min(
            100.0 if c["body_mm"] is None else c["body_mm"] for c in meta["return"]["clearance"]
        ),
    }


def measured_spec(spec, pose):
    """Return the bookcase spec with the standoff the robot actually stopped at."""
    from dataclasses import replace

    from isaaclab_arena_examples.library.mobile_dual_arm.shelf import SHELF_FRONT_X

    return replace(spec, standoff=float(SHELF_FRONT_X - pose[0]))


def run(args):
    from scipy.spatial.transform import Rotation

    from isaaclab.assets import RigidObject

    from isaaclab_arena_examples.library.mobile_dual_arm.demo_plan import (
        BOOK,
        SLOT_WIDTH,
        axle_pose,
        legs_through,
        outline,
        plan_insert,
        plan_pick,
        plan_return,
        plan_route,
        plan_spread,
        route_clearance,
        slot_from_books,
        work_lift,
    )
    from isaaclab_arena_examples.library.mobile_dual_arm.motion import segment_clearance
    from isaaclab_arena_examples.library.mobile_dual_arm.reach import environment_tree
    from isaaclab_arena_examples.library.mobile_dual_arm.robot import load_arms, load_body
    from isaaclab_arena_examples.library.mobile_dual_arm.runner import Runner
    from isaaclab_arena_examples.library.mobile_dual_arm.shelf import library_boxes, to_robot
    from isaaclab_arena_examples.library.mobile_dual_arm.sim_scene import (
        make_sim,
        robot_articulation,
        spawn_books,
        spawn_boxes,
    )

    spec, slot_y, books, row, dynamic, start, spread_stop, insert_stop = scenario(args)
    chains, body = load_arms(), load_body()
    boxes, dropped = library_boxes(spec, reception=True)
    polygon = outline(body.footprint(), pad=0.01)
    route = [] if args.no_route else plan_route(spread_stop)
    meta = dict(
        route=dict(
            legs=[dict(name=leg.name, start=leg.start, end=leg.end, duration=leg.duration) for leg in route],
            clearance=route_clearance(route, polygon, boxes) if route else None,
        )
    )
    print(f"[shelving] route clearance {meta['route']['clearance']}", flush=True)

    sim = make_sim(args.dt)
    spawn_boxes(boxes)
    book_objs = {n: RigidObject(cfg) for n, cfg in spawn_books(books, dynamic).items()}
    robot = robot_articulation(start)
    spawn_truck(sim.stage, start)
    truck_objs = truck_book_objects(start)
    truck_names = [n for n in truck_objs if n != "Shelved"]
    book_objs.update(truck_objs)
    shelf_names = [n for n in book_objs if n not in truck_objs]
    sim.reset()
    runner = Runner(sim, robot, book_objs, args.dt, args.fps, chains)
    runner.wait(1.5, "settle")

    def book_in_robot(name="Shelved"):
        return to_robot(runner.book_pose(name)[:3], runner.base_pose())

    events = []

    def snapshot(name):
        events.append(
            dict(
                phase=name,
                t=runner.step_count * args.dt,
                base=list(runner.base_pose()),
                book=runner.book_pose("Shelved").tolist(),
                row={n: runner.book_pose(n).tolist() for n in shelf_names},
            )
        )

    snapshot("start")
    checks = {}
    truck_start = {n: book_in_robot(n) for n in truck_names}
    shelved_start = book_in_robot("Shelved")
    if route:
        travel = drive(runner, route, book_in_robot)
        checks.update({f"travel_{k}": v for k, v in travel.items() if k not in ("legs", "final_pose")})
        meta["route"]["arrival"] = travel
        snapshot("arrived")
    checks["travel_truck_books_shift_mm"] = max(
        float(np.linalg.norm(book_in_robot(n) - truck_start[n])) * 1000 for n in truck_names
    )

    # one lift position for the spread and the insertion (the insertion stop is predicted from the plan)
    pose = runner.base_pose()
    spec_m = measured_spec(spec, pose)
    env = environment_tree(spec_m, pose[1])
    env_insert = environment_tree(spec_m, insert_stop[1])
    slot_r = to_robot(np.array([spec.front_x, slot_y, 0.0]), pose)[1]
    lift_work = work_lift(chains, body, spec_m, args.level, slot_r, args.insert_y, env, env_insert)
    print(f"[shelving] work lift {lift_work:.2f} m", flush=True)

    hold_offsets = []

    def watch():
        if runner.phase.startswith(
            ("b_pull", "b_straighten", "b_swing", "b_lift_to_work", "a_", "b_carry", "b_insert")
        ):
            tp, tr = runner.tcp_w("armB")
            hold_offsets.append(tr.T @ (runner.book_pose("Shelved")[:3] - tp))

    def run_plan(step):
        for seg in step.plan.segments:
            print(f"[shelving] {seg.name} {seg.duration + seg.hold:.1f}s", flush=True)
            runner.run_segment(seg, watch)

    # armB takes the book out of the truck and holds it beside itself; the lift goes to the work position
    q = runner.joint_pos()
    truck_before = {n: book_in_robot(n) for n in truck_names}
    pick = plan_pick(chains, body, spec_m, args.level, lift_work, float(q[runner.ilift]), env, args.insert_y)
    meta["pick"] = pick.meta | dict(
        clearance=segment_clearance(body, chains, pick.plan, env, skip_env=("b_tip_onto_book", "b_approach_book"))
    )
    run_plan(pick)
    snapshot("picked")
    checks["truck_neighbor_motion_mm"] = max(
        float(np.linalg.norm(book_in_robot(n) - truck_before[n])) * 1000 for n in truck_names
    )

    spread = plan_spread(
        chains, body, spec_m, args.level, slot_r, env, -1.0, lift_work, dict(pick.plan.q), dict(pick.plan.f)
    )
    meta["spread"] = spread.meta | dict(
        clearance=segment_clearance(
            body, chains, spread.plan, env, skip_env=("a_wedge_in", "a_push", "a_release", "a_wedge_out")
        )
    )
    row_start = {n: runner.book_pose(n) for n in shelf_names}
    run_plan(spread)
    snapshot("spread")
    thickness = {b.name: b.size[1] for b in row}
    level_books = {n: (runner.book_pose(n)[:3], thickness[n]) for n in shelf_names if n in thickness}
    _, opened, slot_world = slot_from_books(spec, level_books, pose, slot_y)
    checks["slot_opened_mm"] = opened * 1000
    checks["slot_short_mm"] = max(0.0, BOOK[1] + 0.006 - opened) * 1000
    print(f"[shelving] slot opened to {opened * 1000:.1f} mm (was {SLOT_WIDTH * 1000:.0f})", flush=True)

    # roll along the bookcase until the slot is in front of armB, the book held beside it
    legs = legs_through(
        [("roll_to_armB", axle_pose(insert_stop))], axle_pose(runner.base_pose()), speed=0.15, accel=0.15
    )
    roll = drive(runner, legs, book_in_robot)
    checks["roll_arrival_error_mm"] = roll["arrival_error_mm"]
    checks["roll_arrival_yaw_error_deg"] = roll["arrival_yaw_error_deg"]
    snapshot("rolled")
    pose = runner.base_pose()
    spec_m = measured_spec(spec, pose)
    env = environment_tree(spec_m, pose[1])
    level_books = {n: (runner.book_pose(n)[:3], thickness[n]) for n in shelf_names if n in thickness}
    slot_r, _, slot_world = slot_from_books(spec, level_books, pose, slot_y)
    insert = plan_insert(
        chains, body, spec_m, args.level, slot_r, env, lift_work, dict(spread.plan.q), dict(spread.plan.f)
    )
    meta["insert"] = insert.meta | dict(
        slot_world_y=slot_world,
        clearance=segment_clearance(
            body,
            chains,
            insert.plan,
            env,
            skip_env=("b_insert", "b_set_down", "b_release", "b_back_off", "b_close", "b_push_spine", "b_out"),
        ),
    )
    moved_before = {n: runner.book_pose(n) for n in shelf_names}
    run_plan(insert)
    runner.wait(1.0, "done")
    snapshot("done")

    # consecutive segments moving the lift count as one move (a level path moves it with the arm)
    moving = [abs(s.lift[1] - s.lift[0]) > 1e-4 for p in (pick, spread, insert) for s in p.plan.segments]
    meta["lift_moves"] = int(sum(m and not prev for prev, m in zip([False] + moving, moving)))
    final = runner.book_pose("Shelved")
    rot = Rotation.from_quat(final[3:7])
    # the book's +X face is its spine, which faces the aisle: robot +X, world -X
    spine_x = final[0] + rot.apply([BOOK[0] / 2, 0, 0])[0]
    yaw_error = (Rotation.from_euler("z", WORK_YAW).inv() * rot).as_euler("xyz")[2]
    hold = np.array(hold_offsets)
    pushed = {n for n in moved_before if row_start[n][1] > slot_y}
    others = [n for n in moved_before if n not in pushed]
    clearances = meta["pick"]["clearance"] + meta["spread"]["clearance"] + meta["insert"]["clearance"]
    checks.update({
        "lift_moves": meta["lift_moves"],
        "lateral_error_mm": abs(final[1] - slot_world) * 1000,
        "spine_error_mm": abs(spine_x - spec.spine_x) * 1000,
        "seated_error_mm": abs(final[2] - BOOK[2] / 2 - spec.levels[args.level]) * 1000,
        "tilt_deg": float(np.degrees(np.arccos(np.clip(rot.apply([0, 0, 1])[2], -1, 1)))),
        "yaw_deg": float(abs(np.degrees(yaw_error))),
        "hand_slip_mm": float(np.linalg.norm(hold - hold[0], axis=1).max()) * 1000 if len(hold) else None,
        "neighbor_motion_mm": max(
            (float(np.linalg.norm(runner.book_pose(n)[:3] - moved_before[n][:3])) * 1000 for n in others), default=0.0
        ),
        "pushed_books_tilt_deg": max(
            (
                float(
                    np.degrees(
                        np.arccos(np.clip(Rotation.from_quat(runner.book_pose(n)[3:7]).apply([0, 0, 1])[2], -1, 1))
                    )
                )
                for n in pushed
            ),
            default=0.0,
        ),
        "pushed_books_depth_shift_mm": max(
            (abs(float(runner.book_pose(n)[0] - row_start[n][0])) * 1000 for n in pushed), default=0.0
        ),
        "base_tilt_deg": runner.base_tilt_deg(),
        # gaps beyond 100 mm are not resolved (None)
        "plan_min_body_gap_mm": min(100.0 if c["body_mm"] is None else c["body_mm"] for c in clearances),
        "plan_min_arm_gap_mm": min(100.0 if c["other_mm"] is None else c["other_mm"] for c in clearances),
    })
    # the shelving is judged above; then armB takes the book back to the truck
    if not args.no_return:
        checks.update(
            take_back(
                runner,
                chains,
                body,
                spec_m,
                args.level,
                env,
                lift_work,
                insert,
                pick,
                book_in_robot,
                shelf_names,
                truck_names,
                shelved_start,
                meta,
                plan_return,
                segment_clearance,
            )
        )
        snapshot("returned")
    limits = {
        "travel_max_book_shift_in_truck_mm": ("<", 15.0),
        "travel_truck_books_shift_mm": ("<", 15.0),
        "truck_neighbor_motion_mm": ("<", 15.0),
        "lift_moves": ("<", 3),
        "travel_arrival_error_mm": ("<", 20.0),
        "travel_arrival_yaw_error_deg": ("<", 1.0),
        "roll_arrival_error_mm": ("<", 10.0),
        "slot_short_mm": ("<", 1.0),
        "lateral_error_mm": ("<", 10.0),
        "spine_error_mm": ("<", 10.0),
        "seated_error_mm": ("<", 5.0),
        "tilt_deg": ("<", 5.0),
        "yaw_deg": ("<", 5.0),
        "hand_slip_mm": ("<", 10.0),
        "neighbor_motion_mm": ("<", 8.0),
        "pushed_books_tilt_deg": ("<", 5.0),
        "pushed_books_depth_shift_mm": ("<", 8.0),
        "base_tilt_deg": ("<", 2.0),
        "plan_min_body_gap_mm": (">", 2.0),
        "plan_min_arm_gap_mm": (">", 10.0),
        "return_book_off_truck_place_mm": ("<", 15.0),
        "return_book_tilt_off_lean_deg": ("<", 5.0),
        "return_hand_slip_mm": ("<", 10.0),
        "return_shelf_neighbor_motion_mm": ("<", 8.0),
        "return_truck_neighbor_motion_mm": ("<", 15.0),
        "return_plan_min_body_gap_mm": (">", 2.0),
    }
    passed = {
        k: checks[k] is not None and (checks[k] > v if op == ">" else checks[k] < v)
        for k, (op, v) in limits.items()
        if k in checks
    }
    result = dict(
        success=all(passed.values()),
        checks=checks,
        limits={k: f"{op} {v}" for k, (op, v) in limits.items()},
        passed=passed,
        plan=meta,
        events=events,
        shelf=spec.to_json(),
        level=args.level,
        slot_y=slot_y,
        room_boxes_left_out=dropped,
        sim_time_s=runner.step_count * args.dt,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=float))
    runner.save(args.output_dir / "states.npz")
    print(json.dumps(dict(success=result["success"], checks=checks), indent=2, default=float), flush=True)


def render(args):
    import isaaclab.sim as sim_utils

    from isaaclab_arena_examples.library.mobile_dual_arm import book_truck
    from isaaclab_arena_examples.library.mobile_dual_arm.demo_plan import BOOK
    from isaaclab_arena_examples.library.mobile_dual_arm.robot import load_arms
    from isaaclab_arena_examples.library.mobile_dual_arm.runner import render_states
    from isaaclab_arena_examples.library.mobile_dual_arm.shelf import library_boxes
    from isaaclab_arena_examples.library.mobile_dual_arm.sim_scene import _cuboid, spawn_books, spawn_boxes

    spec, slot_y, books, row, dynamic, start, spread_stop, insert_stop = scenario(args)
    chains = load_arms()

    def build():
        spawn_boxes(library_boxes(spec, reception=True)[0])
        for cfg in spawn_books(books, dynamic).values():
            cfg.spawn.func(cfg.prim_path, cfg.spawn, translation=cfg.init_state.pos)
        for b in book_truck.books(BOOK):
            cfg = _cuboid(sim_utils, b.size, book_color(b.name))
            cfg.func(f"/World/Books/{b.name}", cfg)
        # the truck rides with the base: author it under the base link (0.1 m above the robot floor)
        for name, size, centre, rot in book_truck.parts():
            c = _cuboid(sim_utils, size, TRUCK_COLOR, collision=False)
            c.func(
                f"/World/Robot/base/truck_{name}",
                c,
                translation=(centre[0], centre[1], centre[2] - 0.1),
                orientation=tuple(float(v) for v in rot.as_quat()),
            )

    render_states(
        args.output_dir / "states.npz",
        args.output_dir,
        build,
        chains,
        {},
        {},
        {"shelving.mp4": [["overview"], ROBOT_CAMERAS]},
        args.size,
        args.fps,
        max_frames=args.max_frames,
        track_views={"overview": OVERVIEW},
    )


def main():
    args = parse_args()
    from isaaclab_arena_examples.library.common.simulation_app import SimulationAppContext

    if args.render:
        with SimulationAppContext(args):
            render(args)
        return
    with SimulationAppContext(args):
        run(args)
        if args.video:
            # render before closing the app: closing Kit ends this process
            argv = [a for a in sys.argv[1:] if a != "--video"]
            subprocess.run([sys.executable, "-m", __spec__.name, *argv, "--render"], check=True)


if __name__ == "__main__":
    main()
