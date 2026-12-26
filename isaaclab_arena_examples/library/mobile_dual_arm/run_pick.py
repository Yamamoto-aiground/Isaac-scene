# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check with PhysX whether one arm can take a book out of the working bookcase.

The robot stands on its wheels (brake on) in front of the bookcase; the bookcase and the level are parameters.
One arm comes straight in level with the shelf, closes its fingers on the target book, lifts it a few
millimetres and pulls it out towards the aisle. The book is held only by finger friction. Cases:

* ``gap``: free gaps on both sides of the target, wide enough for the 23 mm fingers; grip at mid height;
* ``top``: a packed row (2 mm gaps) with the target standing taller than its neighbours; grip the part above them.

Judged: the book is fully out of the bookcase, it did not slip in the hand, the neighbours stayed put, the book
stayed upright, and the robot stood still. Writes ``result.json`` and ``states.npz``; ``--video`` renders
``pick.mp4`` (two wrist cameras and the chest camera) and ``shelf.mp4`` afterwards.

    python -m isaaclab_arena_examples.library.mobile_dual_arm.run_pick --output-dir outputs/mobile-dual-arm-pick
"""

from __future__ import annotations

import argparse
import json
import numpy as np
import subprocess
import sys
from pathlib import Path

from isaaclab_arena_examples.library.mobile_dual_arm.shelf import add_shelf_args, shelf_from_args

TARGET = (0.18, 0.030, 0.22)
"""Target book (depth, thickness, height) [m]."""
FINGER_THICKNESS = 0.0235
"""Thickness of one finger across the grip [m] (from the collision hulls)."""


def parse_args(argv=None):
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/mobile-dual-arm-pick"))
    parser.add_argument("--case", choices=("gap", "top"), default="gap")
    parser.add_argument("--arm", choices=("armA", "armB"), default="armB")
    parser.add_argument("--level", type=int, default=2, help="Board index, bottom first.")
    parser.add_argument("--gap", type=float, default=0.030, help="Free gap on each side of the target (gap case) [m].")
    parser.add_argument(
        "--target-y", type=float, default=None, help="World y of the target (default: bookcase centre)."
    )
    parser.add_argument(
        "--robot-y",
        type=float,
        default=None,
        help="Target position across the robot, robot frame (default: 0.1 m inside the arm's line).",
    )
    parser.add_argument("--dt", type=float, default=1 / 240)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--size", type=int, nargs=2, default=(480, 360), metavar=("W", "H"))
    parser.add_argument("--video", action="store_true", help="Render the videos after the physics run.")
    parser.add_argument("--render", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--max-frames", type=int, default=None, help=argparse.SUPPRESS)
    add_shelf_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args(argv)
    args.enable_cameras = args.render
    return args


def scenario(args):
    """Return the bookcase, the robot pose, the books and the dynamic ones for this run."""
    from isaaclab_arena_examples.library.mobile_dual_arm.robot import load_arms
    from isaaclab_arena_examples.library.mobile_dual_arm.shelf import row_around, stocked_row, work_pose

    spec = shelf_from_args(args)
    chains = load_arms()
    target_y = spec.center_y if args.target_y is None else args.target_y
    chain = chains[args.arm]
    line = chain.base[1] + chain.joints[0].origin[1]
    robot_y = line - np.sign(line) * 0.10 if args.robot_y is None else args.robot_y  # just inside the arm's line
    pose = work_pose(spec, target_y + robot_y)  # robot-frame y = stop y - world y
    if args.case == "gap":
        books = row_around(spec, args.level, target_y, TARGET, (args.gap, args.gap))
    else:
        books = row_around(
            spec, args.level, target_y, TARGET, (spec.book_gap, spec.book_gap), neighbor_height=TARGET[2] - 0.045
        )
    by_y = sorted(books, key=lambda b: abs(b.center[1] - target_y))
    dynamic = {b.name for b in by_y[:7]}
    for level in range(len(spec.levels)):  # the other levels are stocked too (static)
        if level != args.level:
            books += stocked_row(spec, level, fill=0.9, start=3 * level)
    return spec, chains, pose, books, dynamic, robot_y


def plan_pick(args, spec, chains, pose, robot_y):
    """Return the Plan of the pick, the Grip and the planning metadata."""
    from isaaclab_arena_examples.library.mobile_dual_arm.motion import (
        FINGER_SQUEEZE,
        Plan,
        PlanningError,
        line_path,
        segment_clearance,
        solve_grip,
    )
    from isaaclab_arena_examples.library.mobile_dual_arm.reach import TOOLS, environment_tree, other_arm, rest_points
    from isaaclab_arena_examples.library.mobile_dual_arm.robot import load_body

    body = load_body()
    env = environment_tree(spec, pose[1])
    board = spec.levels[args.level]
    # level grip: mid height (gap case) or the part above the neighbours (top case); tipped grip: near the top
    grip_z = board + (TARGET[2] / 2 if args.case == "gap" else TARGET[2] - 0.018)
    heights = {t.name: grip_z if t.pitch_deg == 0 else board + TARGET[2] - 0.03 for t in TOOLS}
    needed = TARGET[0] + spec.spine_inset  # pull until the book's back face clears the front face

    def pullable(g):
        try:
            line_path(chains[args.arm], g.lift, g.path[-1], (needed + 0.026, 0.0, 0.006))
            return True
        except PlanningError:
            return False

    other = rest_points(body, chains, other_arm(args.arm))
    grip = solve_grip(chains[args.arm], body, robot_y, heights, spec, other, env, validate=pullable)
    half = TARGET[1] / 2
    open_ = half + 0.004
    closed = half - FINGER_SQUEEZE
    arm = args.arm
    plan = Plan()
    plan.move_lift(grip.lift, "lift")
    plan.joint_move(arm, grip.path[0], "reach", fingers={arm: open_}, hold=0.2)
    plan.line(arm, grip.path, "approach", length=0.12)
    plan.add("grip", 0.6, fingers={arm: closed}, hold=0.4)
    raise_path = line_path(chains[arm], grip.lift, plan.q[arm], (0.0, 0.0, 0.006))
    plan.line(arm, raise_path, "raise", length=0.03)
    pull_path = None
    for pull in (needed + 0.05, needed + 0.035, needed + 0.02):
        try:
            pull_path = line_path(chains[arm], grip.lift, plan.q[arm], (pull, 0.0, 0.0))
            break
        except PlanningError:
            continue
    assert pull_path is not None, f"{arm}: cannot pull the book {needed + 0.02:.3f} m out in a straight line"
    plan.line(arm, pull_path, "pull", speed=0.05, length=pull, hold=1.0)
    meta = dict(
        grip=dict(
            arm=arm, tool=grip.tool.name, lift=grip.lift, tcp=grip.target.tolist(), clearance_mm=grip.clearance * 1000
        ),
        fingers=dict(open=open_, closed=closed),
        pull_m=pull,
        clearance=segment_clearance(body, chains, plan, env, skip_env=("approach", "grip", "raise", "pull")),
        duration_s=plan.duration,
    )
    return plan, grip, meta


def run(args):
    import torch
    from scipy.spatial.transform import Rotation

    from isaaclab.assets import RigidObject

    from isaaclab_arena_examples.library.mobile_dual_arm.runner import Runner
    from isaaclab_arena_examples.library.mobile_dual_arm.shelf import SHELF_FRONT_X, library_boxes, to_robot
    from isaaclab_arena_examples.library.mobile_dual_arm.sim_scene import (
        make_sim,
        robot_articulation,
        spawn_books,
        spawn_boxes,
    )

    spec, chains, pose, books, dynamic, robot_y = scenario(args)
    plan, grip, meta = plan_pick(args, spec, chains, pose, robot_y)
    print(f"[pick] grip {json.dumps(meta['grip'])}", flush=True)
    sim = make_sim(args.dt)
    boxes, dropped = library_boxes(spec, reception=False)
    spawn_boxes(boxes)
    books_cfg = spawn_books(books, dynamic)
    book_objs = {n: RigidObject(cfg) for n, cfg in books_cfg.items()}
    robot = robot_articulation(pose)
    sim.reset()
    runner = Runner(sim, robot, book_objs, args.dt, args.fps, chains)
    runner.wait(1.0, "settle")
    start_base = runner.base_pose()
    start_books = {n: runner.book_pose(n) for n in book_objs}
    hold_offsets = []

    def watch():
        if runner.phase in ("raise", "pull"):
            tp, tr = runner.tcp_w(args.arm)
            hold_offsets.append(tr.T @ (runner.book_pose("Target")[:3] - tp))

    for seg in plan.segments:
        print(f"[pick] {seg.name} {seg.duration + seg.hold:.1f}s", flush=True)
        runner.run_segment(seg, watch)
    final = {n: runner.book_pose(n) for n in book_objs}
    target = final["Target"]
    rot = Rotation.from_quat(target[3:7])
    back_x = target[0] + rot.apply([TARGET[0] / 2, 0, 0])[0]  # the book's deepest face (it faces +X in the bookcase)
    hold = np.array(hold_offsets)
    end_base = runner.base_pose()
    checks = {
        "out_of_shelf_mm": float(SHELF_FRONT_X - back_x) * 1000,
        "hand_slip_mm": float(np.linalg.norm(hold - hold[0], axis=1).max()) * 1000 if len(hold) else None,
        "target_tilt_deg": float(np.degrees(np.arccos(np.clip(rot.apply([0, 0, 1])[2], -1, 1)))),
        "neighbor_motion_mm": max(
            (float(np.linalg.norm(final[n][:3] - start_books[n][:3])) * 1000 for n in book_objs if n != "Target"),
            default=0.0,
        ),
        "base_drift_mm": float(np.hypot(end_base[0] - start_base[0], end_base[1] - start_base[1])) * 1000,
        "base_tilt_deg": runner.base_tilt_deg(),
        "target_in_robot_frame": to_robot(target[:3], end_base).tolist(),
    }
    limits = {
        "out_of_shelf_mm": (">", 10.0),
        "hand_slip_mm": ("<", 10.0),
        "target_tilt_deg": ("<", 10.0),
        "neighbor_motion_mm": ("<", 10.0),
        "base_drift_mm": ("<", 5.0),
        "base_tilt_deg": ("<", 2.0),
    }
    passed = {
        k: checks[k] is not None and (checks[k] > v if op == ">" else checks[k] < v) for k, (op, v) in limits.items()
    }
    result = dict(
        success=all(passed.values()),
        case=args.case,
        checks=checks,
        limits={k: f"{op} {v}" for k, (op, v) in limits.items()},
        passed=passed,
        plan=meta,
        shelf=spec.to_json(),
        level=args.level,
        gap_m=args.gap if args.case == "gap" else spec.book_gap,
        finger_thickness_m=FINGER_THICKNESS,
        robot_pose=pose,
        room_boxes_left_out=dropped,
        sim_time_s=runner.step_count * args.dt,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=float))
    runner.save(args.output_dir / "states.npz")
    print(json.dumps(dict(success=result["success"], checks=checks), indent=2, default=float), flush=True)
    del torch


def render(args):
    from isaaclab_arena_examples.library.mobile_dual_arm.runner import render_states
    from isaaclab_arena_examples.library.mobile_dual_arm.shelf import library_boxes, to_world
    from isaaclab_arena_examples.library.mobile_dual_arm.sim_scene import spawn_books, spawn_boxes

    spec, chains, pose, books, dynamic, _ = scenario(args)

    def build():
        spawn_boxes(library_boxes(spec, reception=False)[0])
        for cfg in spawn_books(books, dynamic).values():
            cfg.spawn.func(cfg.prim_path, cfg.spawn, translation=cfg.init_state.pos)

    target = np.array([b.center for b in books if b.name == "Target"][0])
    side = 1.0 if args.arm == "armB" else -1.0
    eye = to_world(np.array([-0.05, side * 1.15, 0.0]), pose)
    eye[2] = target[2] + 0.40
    room = {"shelf": (tuple(eye), tuple(target + np.array([-0.15, 0.0, -0.05])))}
    render_states(
        args.output_dir / "states.npz",
        args.output_dir,
        build,
        chains,
        room,
        {},
        {"pick.mp4": ["wrist_armA", "wrist_armB", "chest"], "shelf.mp4": ["shelf"]},
        args.size,
        args.fps,
        max_frames=args.max_frames,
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
