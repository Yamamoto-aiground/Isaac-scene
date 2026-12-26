# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Shelve one book from the dual-arm book cart into the library shelf with PhysX, and record it.

The robot USD and the separated cart book come from stl2usd-robot (``dual_arm_proto.usd`` and ``objects.usd``).
The book is held only by finger friction; nothing attaches it to the gripper or rewrites its pose.

The physics run saves every video frame's state to ``states.npz``. Without ``--no-video`` the physics runs in a
child process and the video is then rendered from that file (``--replay``) with the timeline stopped: the link poses
come from forward kinematics of the recorded joint angles and are authored on the USD. Capturing RTX frames through
the replicator orchestrator while physics plays stalls it.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def parse_args():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robot-dir",
        type=Path,
        default=Path(os.environ.get("DUAL_ARM_PROTO_DIR", "~/stl2usd/out/dual_arm_proto")).expanduser(),
        help="stl2usd-robot output with dual_arm_proto.usd and objects.usd.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dt", type=float, default=1 / 240)
    parser.add_argument("--speed", type=float, default=1.0, help="Arm trajectory speed multiplier.")
    parser.add_argument("--grip-angle", type=float, default=-30.0, help="Corner-grip tool pitch [deg].")
    parser.add_argument("--slot-x", type=float, default=None, help="Slot centre x [m] (default: ShelfLayout.slot_x)")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--size", type=int, nargs=2, default=(640, 480), metavar=("W", "H"), help="Size of each view.")
    parser.add_argument(
        "--spread",
        action="store_true",
        help="Two-handed version: the slot starts narrower than the book and armB pushes it open and holds it.",
    )
    parser.add_argument(
        "--reception",
        action="store_true",
        help="Start at the reception counter with the book in the bin and drive the cart to the shelf first.",
    )
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--preview", action="store_true", help="Teleport to the end of each segment and render.")
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Only render OUTPUT_DIR/states.npz of an earlier physics run into the videos.",
    )
    parser.add_argument("--app-updates", type=int, default=4, help="App updates per rendered replay frame.")
    parser.add_argument("--max-frames", type=int, default=None, help="Replay only this many evenly spaced frames.")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.enable_cameras = args.preview or args.replay
    return args


VIEWS = {
    "side": ((1.15, -0.52, 1.35), (-0.15, -0.35, 1.00)),
    "top": ((0.05, -0.53, 1.95), (-0.10, -0.15, 0.95)),
    "shelf": ((0.80, -0.15, 1.38), (0.00, -0.62, 0.98)),
}
"""Fixed room cameras: eye and target in the robot frame [m]."""
CENTER_CAMERA = dict(rise=0.05, forward=0.05, target=(-0.01, -0.62, 0.98))
"""Camera between the shoulders: height above and distance in front of them, and the point it looks at [m]."""
ROOM_VIEW = ((3.05, 0.45, 2.65), (-1.3, 0.75, 0.25))
"""Fixed camera over the whole room for the drive from the reception counter: eye and target, world frame [m]."""
FOLLOW_VIEW = ((0.45, 1.15, 2.35), (0.0, -1.1, 0.70))
"""Camera following the cart from behind: eye and target in the robot frame [m]."""


def camera_views(robot_usd, reception: bool = False):
    """Return the recorded views as {name: (pose, intrinsics or None)} and the videos as {file: [names]}.

    The wrist view starts at armA's rest pose; the replay moves it with the arm (``Recorder.move``). The center
    and follow views are given with the cart at the origin; the replay moves them with the cart.

    Args:
        robot_usd: Robot USD path.
        reception: Add the room and follow views of the drive from the reception counter (``library.mp4``).
    """
    import numpy as np

    from isaaclab_arena_examples.library.dual_arm.cameras import (
        WRIST_INTRINSICS,
        center_camera_pose,
        look_at,
        wrist_camera_pose,
    )
    from isaaclab_arena_examples.library.dual_arm.kinematics import load_arm

    arm_a, arm_b = load_arm(robot_usd, "armA"), load_arm(robot_usd, "armB")
    views = {name: (look_at(eye, target), None) for name, (eye, target) in VIEWS.items()}
    views["wrist"] = (wrist_camera_pose(arm_a, np.zeros(6)), WRIST_INTRINSICS)
    views["center"] = (center_camera_pose(arm_a, arm_b, **CENTER_CAMERA), None)
    videos = {"shelving.mp4": list(VIEWS), "robot_cameras.mp4": ["wrist", "center"]}
    if reception:
        views["room"] = (look_at(*ROOM_VIEW), None)
        views["follow"] = (look_at(*FOLLOW_VIEW), None)
        videos["library.mp4"] = ["room", "follow"]
    return views, videos


def compose(imgs: dict, layout):
    """Return the images of ``layout`` tiled: a list of view names is one row, a list of such lists is rows.

    Rows narrower than the widest are centred on black.
    """
    import numpy as np

    rows = layout if isinstance(layout[0], (list, tuple)) else [layout]
    strips = [np.concatenate([imgs[n] for n in row], axis=1) for row in rows]
    width = max(s.shape[1] for s in strips)
    padded = []
    for s in strips:
        left = (width - s.shape[1]) // 2
        padded.append(np.pad(s, ((0, 0), (left, width - s.shape[1] - left), (0, 0))))
    return np.concatenate(padded, axis=0)


class Recorder:
    """Render RTX views side by side into MP4 files through replicator annotators."""

    def __init__(self, sim, size, views, videos, fps, kinematic: int = 0):
        """Create the cameras.

        Args:
            sim: Simulation context.
            size: (width, height) of every view without its own size.
            views: {name: (camera pose 4x4 in the world, intrinsics dict or None[, (width, height)])}; intrinsics
                set the field of view from ``width`` and ``fx``.
            videos: {output path: layout}; a layout is a list of view names side by side, or a list of such rows
                (see ``compose``); empty for stills only.
            fps: Video frame rate.
            kinematic: App updates per frame when the timeline is stopped (0: step the orchestrator).
        """
        import imageio.v2 as imageio
        import omni.replicator.core as rep
        from pxr import Gf, UsdGeom

        self.sim, self.rep, self.kinematic, self.Gf = sim, rep, kinematic, Gf
        stage = sim.stage
        self.annotators, self.ops = {}, {}
        for name, (pose, intrinsics, *own_size) in views.items():
            cam = UsdGeom.Camera.Define(stage, f"/World/Cameras/{name}")
            cam.CreateFocalLengthAttr(16.0)
            if intrinsics:
                cam.CreateHorizontalApertureAttr(16.0 * intrinsics["width"] / intrinsics["fx"])
                cam.CreateVerticalApertureAttr(16.0 * intrinsics["height"] / intrinsics["fy"])
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
            xf = UsdGeom.Xformable(cam)
            xf.ClearXformOpOrder()
            self.ops[name] = xf.AddTransformOp()
            self.move(name, pose)
            rp = rep.create.render_product(str(cam.GetPath()), tuple(own_size[0] if own_size else size))
            annot = rep.AnnotatorRegistry.get_annotator("rgb")
            annot.attach([rp])
            self.annotators[name] = annot
        self.videos = [
            (layout, imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=8))
            for path, layout in videos.items()
        ]

    def move(self, name, pose):
        """Set a camera's world pose (4x4, USD camera axes)."""
        self.ops[name].Set(self.Gf.Matrix4d([[float(v) for v in row] for row in pose.T]))

    def _images(self):
        import numpy as np

        imgs = {n: np.asarray(a.get_data()) for n, a in self.annotators.items()}
        if all(img.ndim == 3 and img.size for img in imgs.values()):
            return {n: img[..., :3] for n, img in imgs.items()}
        return None

    def grab(self):
        """Render the current stage and return {view name: RGB image}."""
        if self.kinematic:
            # The timeline is stopped and the poses are authored on the USD: a few app updates let the
            # renderer and the annotators catch up (their data lags the stage by a frame or two).
            import omni.kit.app

            for _ in range(self.kinematic):
                omni.kit.app.get_app().update()
            imgs = self._images()
            if imgs:
                return imgs
            raise RuntimeError("camera images are empty")
        for _ in range(30):
            # Waits for a frame of the current state; plain renders show stale or unsynchronised poses.
            self.rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=False)
            imgs = self._images()
            if imgs:
                return imgs
        raise RuntimeError("camera images are empty")

    def frame(self):
        """Render, append each video's tiled views, and return all views (views of one height side by side)."""
        imgs = self.grab()
        for layout, writer in self.videos:
            writer.append_data(compose(imgs, layout))
        rows = {}
        for name, img in imgs.items():
            rows.setdefault(img.shape[:2], []).append(name)
        return compose(imgs, list(rows.values()))

    def close(self):
        for _, writer in self.videos:
            writer.close()


def shelf_layout(args):
    """Return the working shelf layout of this run."""
    from isaaclab_arena_examples.library.dual_arm.shelving_scene import ShelfLayout
    from isaaclab_arena_examples.library.dual_arm.spread_plan import spread_layout

    if args.spread:
        return spread_layout() if args.slot_x is None else spread_layout(slot_x=args.slot_x)
    return ShelfLayout() if args.slot_x is None else ShelfLayout(slot_x=args.slot_x, center_x=args.slot_x)


def dynamic_neighbors(args):
    """Return the (left, right) numbers of row books that are dynamic: the whole pushed side when spreading."""
    return (9, 2) if args.spread else (2, 2)


def spread_checks(events, start, final, room_meta, book):
    """Return the checks of armB's push: how wide the slot opened and how the pushed books ended up.

    Args:
        events: Per-segment records with the neighbour poses (x, y, z, qx, qy, qz, qw) at each segment end.
        start: Neighbour positions at the start.
        final: Neighbour poses at the end.
        room_meta: Scene metadata with the row book sizes.
        book: The inserted book.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation

    sizes = {b["name"]: b["size"] for b in room_meta["row_books"]}
    opened = next(e for e in events if e["segment"] == "b_spread")["neighbors"]
    gap = (opened["RowR0"][0] - sizes["RowR0"][0] / 2) - (opened["RowL0"][0] + sizes["RowL0"][0] / 2)
    pushed = [n for n in final if n.startswith("RowL")]

    def tilt(pose):
        return float(np.degrees(np.arccos(np.clip(Rotation.from_quat(pose[3:7]).apply([0, 0, 1])[2], -1, 1))))

    def yaw(pose):
        return float(abs(Rotation.from_quat(pose[3:7]).as_euler("xyz", degrees=True)[2]))

    tilts = [tilt(pose) for e in events for n, pose in e["neighbors"].items() if n in pushed]
    yaws = [yaw(pose) for e in events for n, pose in e["neighbors"].items() if n in pushed]
    return {
        "open_gap_mm": gap * 1000,
        # the slot must take the book with 7 mm on each side while armB's fingers are still in it
        "open_gap_short_mm": max(0.0, book.thickness + 0.014 - gap) * 1000,
        "pushed_book_motion_mm": float(start["RowL0"][0] - final["RowL0"][0]) * 1000,
        "pushed_tilt_deg": max(tilts),
        "pushed_yaw_deg": max(yaws),
        "pushed_depth_shift_mm": max(abs(float(final[n][1] - start[n][1])) for n in pushed) * 1000,
    }


def _plain(value):
    """JSON fallback for numpy scalars and arrays."""
    return value.tolist() if hasattr(value, "tolist") else str(value)


def drive_route(route, dt, drive, base_pose, book_in_cart, record, snapshot, events):
    """Drive the cart along the route legs and return the travel checks.

    Args:
        route: Route legs from ``plan_route``.
        dt: Physics step [s].
        drive: ``drive(pose, velocity)`` commands the cart, steps the physics and returns whether to record a frame.
        base_pose: Returns the measured cart pose (x, y, yaw).
        book_in_cart: Returns the book position in the robot frame.
        record: ``record(phase)`` saves a video frame.
        snapshot: ``snapshot(name)`` returns the event record at the end of a leg.
        events: List the leg events are appended to.
    """
    import numpy as np

    settled = book_in_cart()
    slips, lags, leg_slips = [], [], {}
    for leg in route:
        print(f"[shelving] {leg.name} {leg.duration:.1f}s", flush=True)
        for k in range(max(1, int(round(leg.duration / dt)))):
            pose, vel = leg.state((k + 1) * dt)
            frame = drive(pose, vel)
            slip = float(np.linalg.norm(book_in_cart() - settled))
            leg_slips[leg.name] = max(leg_slips.get(leg.name, 0.0), slip * 1000)
            if leg.name != "wait_at_reception":  # the book settles in the bin while the cart waits
                slips.append(slip)
            lags.append(float(np.linalg.norm(base_pose()[:2] - pose[:2])))
            if frame:
                record(leg.name)
        if leg.name == "wait_at_reception":
            settled = book_in_cart()
        events.append(snapshot(leg.name))
    final = base_pose()
    print(f"[shelving] book slip per leg [mm] {json.dumps(leg_slips)}", flush=True)
    return {
        "travel_book_slip_mm": max(slips) * 1000,
        "travel_max_lag_mm": max(lags) * 1000,
        "arrival_error_mm": float(np.linalg.norm(final[:2])) * 1000,
        "arrival_yaw_error_deg": float(abs(np.degrees(final[2]))),
    }


def run(args):
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation

    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
    from isaaclab_physx.physics.physx_manager_cfg import PhysxCfg

    from isaaclab_arena_examples.library.dual_arm.cameras import wrist_camera_pose
    from isaaclab_arena_examples.library.dual_arm.kinematics import load_arm
    from isaaclab_arena_examples.library.dual_arm.mobile_base import (
        BASE_JOINTS,
        add_mobile_base,
        base_transform,
        plan_route,
        reception_boxes,
        route_clearance,
    )
    from isaaclab_arena_examples.library.dual_arm.shelving_plan import BookGeometry, plan_shelving
    from isaaclab_arena_examples.library.dual_arm.shelving_scene import create_shelving_room, room_boxes
    from isaaclab_arena_examples.library.dual_arm.spread_plan import plan_spread_shelving

    robot_usd = args.robot_dir / "dual_arm_proto.usd"
    objects_usd = args.robot_dir / "objects.usd"
    assert robot_usd.exists() and objects_usd.exists(), f"Run stl2usd-robot first: {args.robot_dir}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.replay:
        render_states(args)
        return

    layout = shelf_layout(args)
    book_geo = BookGeometry()
    arm_a, arm_b = load_arm(robot_usd, "armA"), load_arm(robot_usd, "armB")
    plan = plan_spread_shelving if args.spread else plan_shelving
    segments, plan_meta = plan(arm_a, arm_b, layout, book_geo, grip_angle_deg=args.grip_angle, speed=args.speed)
    slot_x = plan_meta["spread"]["insert_x"] if args.spread else layout.slot_x
    route = plan_route() if args.reception else []
    if route:
        plan_meta["route"] = dict(
            legs=[dict(name=leg.name, start=leg.start, end=leg.end, duration=leg.duration) for leg in route],
            clearance=route_clearance(route, room_boxes(layout)[0] + reception_boxes()),
        )

    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(
            dt=args.dt,
            device="cpu",
            use_fabric=False,
            physics=PhysxCfg(solve_articulation_contact_last=True),
        )
    )
    light = sim_utils.DomeLightCfg(intensity=900.0, color=(1.0, 0.97, 0.92))
    light.func("/World/Light/Dome", light)
    sun = sim_utils.DistantLightCfg(intensity=1800.0, angle=2.0)
    sun_rot = Rotation.from_euler("xyz", (-35, 25, 30), degrees=True).as_quat()  # (x, y, z, w)
    sun.func("/World/Light/Sun", sun, orientation=tuple(float(v) for v in sun_rot))
    neighbor_cfgs, room_meta = create_shelving_room(
        sim_utils, layout, dynamic_neighbors(args), extra_boxes=reception_boxes() if route else ()
    )
    neighbors = {name: RigidObject(cfg) for name, cfg in neighbor_cfgs.items()}
    actuators = {"arms": ImplicitActuatorCfg(joint_names_expr=["arm.*"], stiffness=None, damping=None)}
    if route:
        # Stiff position drives with velocity feed-forward; the cart and the arms weigh about 40 kg.
        actuators["base"] = ImplicitActuatorCfg(
            joint_names_expr=["base_x", "base_y"], stiffness=2.0e5, damping=1.0e4, effort_limit_sim=1.0e5
        )
        actuators["yaw"] = ImplicitActuatorCfg(
            joint_names_expr=["base_yaw"], stiffness=4.0e4, damping=3.0e3, effort_limit_sim=1.0e5
        )
    robot = Articulation(
        ArticulationCfg(
            prim_path="/World/Robot",
            spawn=sim_utils.UsdFileCfg(usd_path=str(robot_usd)),
            init_state=ArticulationCfg.InitialStateCfg(joint_pos={".*": 0.0}),
            actuators=actuators,
        )
    )
    if route:
        add_mobile_base(sim.stage, "/World/Robot")
    objects = sim_utils.UsdFileCfg(usd_path=str(objects_usd))
    objects.func("/World/CartObjects", objects)
    book = RigidObject(RigidObjectCfg(prim_path="/World/CartObjects/book", spawn=None))

    recorder = None
    if args.preview:
        views, _ = camera_views(robot_usd)
        recorder = Recorder(sim, args.size, views, {}, args.fps)
    sim.reset()

    names = list(robot.joint_names)
    idx = {n: i for i, n in enumerate(names)}
    ia = [idx[j.name] for j in arm_a.joints]
    ib = [idx[j.name] for j in arm_b.joints]
    fa = [idx["armA_finger1"], idx["armA_finger2"]]
    fb = [idx["armB_finger1"], idx["armB_finger2"]]
    ibase = [idx[n] for n in BASE_JOINTS] if route else []
    link6 = {arm: robot.find_bodies(f"{arm}_link6")[0][0] for arm in ("armA", "armB")}

    def command(qa, qb, f_a, f_b, base=(0.0, 0.0, 0.0)):
        q = torch.zeros(len(names))
        q[ia] = torch.as_tensor(qa, dtype=torch.float32)
        q[ib] = torch.as_tensor(qb, dtype=torch.float32)
        q[fa] = float(f_a)
        q[fb] = float(f_b)
        if ibase:
            q[ibase] = torch.as_tensor(np.asarray(base, float), dtype=torch.float32)
        return q[None]

    def base_velocity(vel):
        """Set the cart velocity feed-forward (only with a route)."""
        v = torch.zeros(len(names))
        v[ibase] = torch.as_tensor(np.asarray(vel, float), dtype=torch.float32)
        robot.set_joint_velocity_target_index(target=v[None])

    def tcp_w(arm):
        pose = robot.data.body_link_pose_w.torch[0, link6[arm]].cpu().numpy()
        rot = Rotation.from_quat(pose[3:7]).as_matrix()
        chain = arm_a if arm == "armA" else arm_b
        return pose[:3] + rot @ chain.tcp, rot

    def book_pose():
        pose = book.data.root_link_pose_w.torch[0].cpu().numpy()
        return pose[:3].copy(), Rotation.from_quat(pose[3:7])

    if args.preview:
        out = []
        import imageio.v2 as imageio

        for k, seg in enumerate(segments):
            qa, qb, f_a, f_b = seg.targets(seg.duration)
            q = command(qa, qb, f_a, f_b)
            robot.write_joint_position_to_sim_index(position=q)
            robot.set_joint_position_target_index(target=q)
            for _ in range(3):  # a few steps so the rendered USD transforms follow
                robot.write_data_to_sim()
                sim.step(render=False)
                robot.update(args.dt)
            p, _ = tcp_w("armA")
            fk, _ = arm_a.tcp_pose(qa)
            out.append(dict(segment=seg.name, tcp_sim=p.tolist(), tcp_fk=fk.tolist()))
            if recorder:
                recorder.move("wrist", wrist_camera_pose(arm_a, qa))
                for _ in range(3):  # the camera move needs a render to take effect
                    recorder.grab()
                imgs = recorder.grab()
                imageio.imwrite(
                    args.output_dir / f"preview_{k:02d}_{seg.name}.png", np.concatenate(list(imgs.values()), 1)
                )
        (args.output_dir / "preview.json").write_text(json.dumps(out, indent=2))
        return

    start_base = route[0].start if route else (0.0, 0.0, 0.0)
    q0 = command(segments[0].arm_a[0], segments[0].arm_b[0], 0, 0, start_base)
    robot.write_joint_position_to_sim_index(position=q0)
    robot.set_joint_position_target_index(target=q0)
    steps_per_frame = max(1, round(1 / (args.dt * args.fps)))
    rows, events, states = [], [], []
    step = 0
    book_start, _ = book_pose()
    nb_start = {n: o.data.root_link_pose_w.torch[0, :3].cpu().numpy().copy() for n, o in neighbors.items()}
    hold_offsets = []

    def base_pose():
        q = robot.data.joint_pos.torch[0].cpu().numpy()
        return q[ibase] if ibase else np.zeros(3)

    def book_in_cart():
        """Book position in the robot frame (on the cart)."""
        bp, _ = book_pose()
        t = base_transform(base_pose())
        return t[:3, :3].T @ (bp - t[:3, 3])

    def record(phase):
        bp, br = book_pose()
        tp, _ = tcp_w("armA")
        q = robot.data.joint_pos.torch[0].cpu().numpy()
        rows.append(
            dict(
                t=step * args.dt,
                segment=phase,
                book=bp.tolist(),
                book_quat=br.as_quat().tolist(),
                tcp_a=tp.tolist(),
                q=q.tolist(),
            )
        )
        states.append((
            q.copy(),
            book.data.root_link_pose_w.torch[0].cpu().numpy().copy(),
            {n: o.data.root_link_pose_w.torch[0].cpu().numpy().copy() for n, o in neighbors.items()},
        ))

    def step_sim():
        nonlocal step
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(args.dt)
        book.update(args.dt)
        for o in neighbors.values():
            o.update(args.dt)
        step += 1

    travel = {}
    if route:
        # The book lies in the cart's bin: carry it to the cart's start pose with it.
        pose = book.data.root_link_pose_w.torch[0].cpu().numpy()
        start_t = base_transform(start_base)
        rot = Rotation.from_matrix(start_t[:3, :3]) * Rotation.from_quat(pose[3:7])
        moved = np.concatenate([start_t[:3, :3] @ pose[:3] + start_t[:3, 3], rot.as_quat()])
        book.write_root_pose_to_sim_index(root_pose=torch.as_tensor(moved, dtype=torch.float32)[None])
        book.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6))
        robot.update(0.0)
        book.update(0.0)
        book_start, _ = book_pose()
        rest = segments[0].arm_a[0], segments[0].arm_b[0], 0, 0

        def drive(pose, vel):
            robot.set_joint_position_target_index(target=command(*rest, pose))
            base_velocity(vel)
            step_sim()
            return step % steps_per_frame == 0

        def snapshot(name):
            bp, br = book_pose()
            return dict(
                segment=name,
                t=step * args.dt,
                base=base_pose().tolist(),
                book=bp.tolist(),
                book_in_cart=book_in_cart().tolist(),
                book_rpy_deg=br.as_euler("xyz", degrees=True).tolist(),
                neighbors={n: o.data.root_link_pose_w.torch[0].cpu().numpy().tolist() for n, o in neighbors.items()},
            )

        travel = drive_route(route, args.dt, drive, base_pose, book_in_cart, record, snapshot, events)
        base_velocity((0.0, 0.0, 0.0))
        print(f"[shelving] travel {json.dumps(travel)}", flush=True)
    for seg in segments:
        total = seg.duration + seg.hold
        n = max(1, int(round(total / args.dt)))
        print(f"[shelving] {seg.name} {total:.1f}s", flush=True)
        for k in range(n):
            qa, qb, f_a, f_b = seg.targets((k + 1) * args.dt)
            robot.set_joint_position_target_index(target=command(qa, qb, f_a, f_b))
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(args.dt)
            book.update(args.dt)
            for o in neighbors.values():
                o.update(args.dt)
            step += 1
            if step % steps_per_frame:
                continue
            bp, br = book_pose()
            tp, tr = tcp_w("armA")
            rel = tr.T @ (bp - tp)
            if seg.name in ("a_lift", "a_pull", "a_swing_up", "a_swing_down", "a_descend", "a_insert"):
                hold_offsets.append(rel)
            q = robot.data.joint_pos.torch[0].cpu().numpy()
            rows.append(
                dict(
                    t=step * args.dt,
                    segment=seg.name,
                    book=bp.tolist(),
                    book_quat=br.as_quat().tolist(),
                    tcp_a=tp.tolist(),
                    q=q.tolist(),
                )
            )
            states.append((
                q.copy(),
                book.data.root_link_pose_w.torch[0].cpu().numpy().copy(),
                {n: o.data.root_link_pose_w.torch[0].cpu().numpy().copy() for n, o in neighbors.items()},
            ))
        bp, br = book_pose()
        events.append(
            dict(
                segment=seg.name,
                t=step * args.dt,
                book=bp.tolist(),
                book_rpy_deg=br.as_euler("xyz", degrees=True).tolist(),
                neighbors={n: o.data.root_link_pose_w.torch[0].cpu().numpy().tolist() for n, o in neighbors.items()},
            )
        )
    bp, br = book_pose()
    yaw = br.as_euler("xyz", degrees=True)
    spine_y = bp[1] + book_geo.depth / 2  # the book now faces the aisle (+Y)
    hold_offsets = np.array(hold_offsets)
    slip = float(np.linalg.norm(hold_offsets - hold_offsets[0], axis=1).max()) if len(hold_offsets) else None
    nb_final = {n: o.data.root_link_pose_w.torch[0].cpu().numpy() for n, o in neighbors.items()}
    nb_move = {n: float(np.linalg.norm(nb_final[n][:3] - nb_start[n])) for n in neighbors}
    checks = {
        "lateral_error_mm": abs(bp[0] - slot_x) * 1000,
        "spine_error_mm": abs(spine_y - layout.spine_y) * 1000,
        "seated_error_mm": abs(bp[2] - book_geo.height / 2 - layout.board_z) * 1000,
        "tilt_deg": float(max(abs(yaw[0]), abs(yaw[1]))),
        "yaw_from_aisle_deg": float(abs(((yaw[2] - 180) + 180) % 360 - 180)),
        "max_hand_slip_mm": None if slip is None else slip * 1000,
        "max_neighbor_motion_mm": max(nb_move.values()) * 1000 if nb_move else 0.0,
    }
    if args.spread:
        checks.update(spread_checks(events, nb_start, nb_final, room_meta, book_geo))
        # The pushed books are meant to move; the others are judged as before.
        checks["max_neighbor_motion_mm"] = max(v for n, v in nb_move.items() if not n.startswith("RowL")) * 1000
    checks.update(travel)
    limits = {
        "lateral_error_mm": 10,
        "spine_error_mm": 10,
        "seated_error_mm": 5,
        "tilt_deg": 5,
        "yaw_from_aisle_deg": 5,
        "max_hand_slip_mm": 10,
        "max_neighbor_motion_mm": 5,
        # spread: the slot opened wide enough, and the pushed books slid along the board, upright, square to
        # the row and not deeper
        "open_gap_short_mm": 1,
        "pushed_tilt_deg": 5,
        "pushed_yaw_deg": 5,
        "pushed_depth_shift_mm": 5,
        # reception: the book stays put in the bin while the cart drives, and the cart stops where the arm plans
        # start
        "travel_book_slip_mm": 5,
        "arrival_error_mm": 2,
        "arrival_yaw_error_deg": 0.2,
    }
    # Checks without a limit (the measured slot width, how far the pushed book moved) are reported only.
    passed = {k: checks[k] is not None and checks[k] < limit for k, limit in limits.items() if k in checks}
    result = dict(
        success=all(passed.values()),
        checks=checks,
        limits=limits,
        passed=passed,
        book_start=book_start.tolist(),
        book_final=bp.tolist(),
        book_final_rpy_deg=yaw.tolist(),
        neighbor_motion_m=nb_move,
        events=events,
        plan=plan_meta,
        scene=room_meta,
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        sim_time_s=step * args.dt,
    )
    (args.output_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=_plain))
    (args.output_dir / "trajectory.json").write_text(json.dumps(rows, default=_plain))
    nb_names = sorted(neighbors)
    np.savez_compressed(
        args.output_dir / "states.npz",
        q=np.array([s[0] for s in states]),
        book=np.array([s[1] for s in states]),
        neighbors=np.array([[s[2][n] for n in nb_names] for s in states]).reshape(len(states), len(nb_names), 7),
        neighbor_names=np.array(nb_names),
        joint_names=np.array(names),
    )
    print(json.dumps(dict(success=result["success"], checks=checks), indent=2, default=_plain), flush=True)


def render_states(args):
    """Render OUTPUT_DIR/states.npz of a physics run into the videos without running physics.

    The stage is built as in the physics run but the timeline never plays: every frame authors the link
    transforms from the recorded joint angles (forward kinematics of the USD joints) and the recorded book
    poses, then the replicator orchestrator renders it.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation

    import isaaclab.sim as sim_utils
    from pxr import Gf, UsdGeom

    from isaaclab_arena_examples.library.dual_arm.cameras import wrist_camera_pose
    from isaaclab_arena_examples.library.dual_arm.kinematics import load_arm
    from isaaclab_arena_examples.library.dual_arm.mobile_base import BASE_JOINTS, base_transform, reception_boxes
    from isaaclab_arena_examples.library.dual_arm.shelving_scene import create_shelving_room

    data = np.load(args.output_dir / "states.npz")
    names = [str(n) for n in data["joint_names"]]
    nb_names = [str(n) for n in data["neighbor_names"]]
    robot_usd = args.robot_dir / "dual_arm_proto.usd"
    layout = shelf_layout(args)
    arms = [load_arm(robot_usd, "armA"), load_arm(robot_usd, "armB")]

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=args.dt, device="cpu", use_fabric=False))
    light = sim_utils.DomeLightCfg(intensity=900.0, color=(1.0, 0.97, 0.92))
    light.func("/World/Light/Dome", light)
    sun = sim_utils.DistantLightCfg(intensity=1800.0, angle=2.0)
    sun_rot = Rotation.from_euler("xyz", (-35, 25, 30), degrees=True).as_quat()  # (x, y, z, w)
    sun.func("/World/Light/Sun", sun, orientation=tuple(float(v) for v in sun_rot))
    neighbor_cfgs, _ = create_shelving_room(
        sim_utils, layout, dynamic_neighbors(args), extra_boxes=reception_boxes() if args.reception else ()
    )
    for cfg in neighbor_cfgs.values():
        cfg.spawn.func(cfg.prim_path, cfg.spawn, translation=cfg.init_state.pos)
    robot_cfg = sim_utils.UsdFileCfg(usd_path=str(robot_usd))
    robot_cfg.func("/World/Robot", robot_cfg)
    objects = sim_utils.UsdFileCfg(usd_path=str(args.robot_dir / "objects.usd"))
    objects.func("/World/CartObjects", objects)
    views, videos = camera_views(robot_usd, args.reception)
    on_cart = {name: views[name][0] for name in ("center", "follow") if name in views}  # robot-frame poses
    videos = {args.output_dir / name: names for name, names in videos.items()}
    recorder = Recorder(sim, args.size, views, videos, args.fps, kinematic=args.app_updates)
    for _ in range(30):  # let the renderer load the stage before the first frame
        import omni.kit.app

        omni.kit.app.get_app().update()

    stage = sim.stage
    ops = {}

    def pose_ops(path):
        if path not in ops:
            xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
            xf.ClearXformOpOrder()
            ops[path] = (
                xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "replay"),
                xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble, "replay"),
            )
        return ops[path]

    def set_pose(path, pos, rot):
        """Author a local pose (/World is at the origin; /World/Robot carries the cart pose for its links).

        ``rot`` is a 3x3 matrix or (x, y, z, w).
        """
        x, y, z, w = Rotation.from_matrix(rot).as_quat() if np.ndim(rot) == 2 else rot
        translate, orient = pose_ops(path)
        translate.Set(Gf.Vec3d(*map(float, pos)))
        orient.Set(Gf.Quatd(float(w), float(x), float(y), float(z)))

    idx = {n: i for i, n in enumerate(names)}
    ibase = [idx[n] for n in BASE_JOINTS] if all(n in idx for n in BASE_JOINTS) else None
    print(f"[shelving] rendering {len(data['q'])} frames", flush=True)
    count = len(data["q"]) if args.max_frames is None else min(args.max_frames, len(data["q"]))
    stride = max(1, len(data["q"]) // count) if args.max_frames else 1
    for k in range(0, stride * count, stride):
        q = data["q"][k]
        # The links are authored in the robot frame under /World/Robot, which carries the cart pose.
        cart = base_transform(q[ibase]) if ibase else np.eye(4)
        set_pose("/World/Robot", cart[:3, 3], cart[:3, :3])
        for name, pose in on_cart.items():
            recorder.move(name, cart @ pose)
        for arm in arms:
            qa = q[[idx[j.name] for j in arm.joints]]
            frames = arm.frames(qa)
            for i, joint in enumerate(arm.joints):
                set_pose(f"/World/Robot/{joint.name.replace('joint', 'link')}", frames[i][:3, 3], frames[i][:3, :3])
            r6, p6 = frames[-1][:3, :3], frames[-1][:3, 3]
            for f, sign in ((1, -1.0), (2, 1.0)):
                name = f"{arm.arm}_finger{f}"
                offset = arm.finger_axis * sign * q[idx[name]]
                set_pose(f"/World/Robot/{name}", p6 + r6 @ (arm.finger_origin + offset), r6)
        recorder.move("wrist", cart @ wrist_camera_pose(arms[0], q[[idx[j.name] for j in arms[0].joints]]))
        book = data["book"][k]
        set_pose("/World/CartObjects/book", book[:3], book[3:7])
        for n, pose in zip(nb_names, data["neighbors"][k]):
            set_pose(f"/World/{n}", pose[:3], pose[3:7])
        img = recorder.frame()
        if args.max_frames:
            import imageio.v2 as imageio

            imageio.imwrite(args.output_dir / f"replay_{k:04d}.png", img)
        if k % 150 == 0:
            print(f"[shelving] frame {k}/{len(data['q'])}", flush=True)
    recorder.close()


def main():
    args = parse_args()
    if not (args.no_video or args.preview or args.replay):
        import subprocess
        import sys

        # Physics first in a child process without cameras, then render its states here (see the docstring).
        # The child gets this command line plus --no-video; the Kit app ends its process when it closes.
        subprocess.run(
            [
                sys.executable,
                "-m",
                "isaaclab_arena_examples.library.dual_arm.run_shelving",
                *sys.argv[1:],
                "--no-video",
            ],
            check=True,
        )
        args.replay = args.enable_cameras = True
    from isaaclab_arena_examples.library.common.simulation_app import SimulationAppContext

    with SimulationAppContext(args):
        run(args)


if __name__ == "__main__":
    main()
