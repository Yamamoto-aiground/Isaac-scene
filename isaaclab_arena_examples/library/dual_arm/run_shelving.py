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
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--preview", action="store_true", help="Teleport to the end of each segment and render.")
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Only render OUTPUT_DIR/states.npz of an earlier physics run into shelving.mp4.",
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
"""Camera eye and target in the robot frame [m]."""


class Recorder:
    """Render RTX views side by side into an MP4 through replicator annotators."""

    def __init__(self, sim, size, views, path, fps, kinematic: int = 0):
        import imageio.v2 as imageio
        import omni.replicator.core as rep
        from pxr import Gf, UsdGeom

        self.sim, self.rep, self.kinematic = sim, rep, kinematic
        stage = sim.stage
        self.annotators = []
        for name, (eye, target) in views.items():
            cam = UsdGeom.Camera.Define(stage, f"/World/Cameras/{name}")
            cam.CreateFocalLengthAttr(16.0)
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
            m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
            xf = UsdGeom.Xformable(cam)
            xf.ClearXformOpOrder()
            xf.AddTransformOp().Set(m)
            rp = rep.create.render_product(str(cam.GetPath()), tuple(size))
            annot = rep.AnnotatorRegistry.get_annotator("rgb")
            annot.attach([rp])
            self.annotators.append(annot)
        self.writer = None
        if path:
            self.writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=8)

    def grab(self):
        import numpy as np

        if self.kinematic:
            # The timeline is stopped and the poses are authored on the USD: a few app updates let the
            # renderer and the annotators catch up (their data lags the stage by a frame or two).
            import omni.kit.app

            for _ in range(self.kinematic):
                omni.kit.app.get_app().update()
            imgs = [np.asarray(a.get_data()) for a in self.annotators]
            if all(img.ndim == 3 and img.size for img in imgs):
                return np.concatenate([img[..., :3] for img in imgs], axis=1)
            raise RuntimeError("camera images are empty")
        for _ in range(30):
            # Waits for a frame of the current state; plain renders show stale or unsynchronised poses.
            self.rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=False)
            imgs = [np.asarray(a.get_data()) for a in self.annotators]
            if all(img.ndim == 3 and img.size for img in imgs):
                return np.concatenate([img[..., :3] for img in imgs], axis=1)
        raise RuntimeError("camera images are empty")

    def frame(self):
        img = self.grab()
        if self.writer:
            self.writer.append_data(img)
        return img

    def close(self):
        if self.writer:
            self.writer.close()


def _plain(value):
    """JSON fallback for numpy scalars and arrays."""
    return value.tolist() if hasattr(value, "tolist") else str(value)


def run(args):
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation

    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
    from isaaclab_physx.physics.physx_manager_cfg import PhysxCfg

    from isaaclab_arena_examples.library.dual_arm.kinematics import load_arm
    from isaaclab_arena_examples.library.dual_arm.shelving_plan import BookGeometry, plan_shelving
    from isaaclab_arena_examples.library.dual_arm.shelving_scene import ShelfLayout, create_shelving_room

    robot_usd = args.robot_dir / "dual_arm_proto.usd"
    objects_usd = args.robot_dir / "objects.usd"
    assert robot_usd.exists() and objects_usd.exists(), f"Run stl2usd-robot first: {args.robot_dir}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.replay:
        render_states(args)
        return

    layout = ShelfLayout() if args.slot_x is None else ShelfLayout(slot_x=args.slot_x, center_x=args.slot_x)
    book_geo = BookGeometry()
    arm_a, arm_b = load_arm(robot_usd, "armA"), load_arm(robot_usd, "armB")
    segments, plan_meta = plan_shelving(
        arm_a, arm_b, layout, book_geo, grip_angle_deg=args.grip_angle, speed=args.speed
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
    neighbor_cfgs, room_meta = create_shelving_room(sim_utils, layout)
    neighbors = {name: RigidObject(cfg) for name, cfg in neighbor_cfgs.items()}
    robot = Articulation(
        ArticulationCfg(
            prim_path="/World/Robot",
            spawn=sim_utils.UsdFileCfg(usd_path=str(robot_usd)),
            init_state=ArticulationCfg.InitialStateCfg(joint_pos={".*": 0.0}),
            actuators={"all": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=None, damping=None)},
        )
    )
    objects = sim_utils.UsdFileCfg(usd_path=str(objects_usd))
    objects.func("/World/CartObjects", objects)
    book = RigidObject(RigidObjectCfg(prim_path="/World/CartObjects/book", spawn=None))

    recorder = None
    if args.preview:
        recorder = Recorder(sim, args.size, VIEWS, None, args.fps)
    sim.reset()

    names = list(robot.joint_names)
    idx = {n: i for i, n in enumerate(names)}
    ia = [idx[j.name] for j in arm_a.joints]
    ib = [idx[j.name] for j in arm_b.joints]
    fa = [idx["armA_finger1"], idx["armA_finger2"]]
    fb = [idx["armB_finger1"], idx["armB_finger2"]]
    link6 = {arm: robot.find_bodies(f"{arm}_link6")[0][0] for arm in ("armA", "armB")}

    def command(qa, qb, f_a, f_b):
        q = torch.zeros(len(names))
        q[ia] = torch.as_tensor(qa, dtype=torch.float32)
        q[ib] = torch.as_tensor(qb, dtype=torch.float32)
        q[fa] = float(f_a)
        q[fb] = float(f_b)
        return q[None]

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
                imageio.imwrite(args.output_dir / f"preview_{k:02d}_{seg.name}.png", recorder.grab())
        (args.output_dir / "preview.json").write_text(json.dumps(out, indent=2))
        return

    q0 = command(segments[0].arm_a[0], segments[0].arm_b[0], 0, 0)
    robot.write_joint_position_to_sim_index(position=q0)
    robot.set_joint_position_target_index(target=q0)
    steps_per_frame = max(1, round(1 / (args.dt * args.fps)))
    rows, events, states = [], [], []
    step = 0
    book_start, _ = book_pose()
    nb_start = {n: o.data.root_link_pose_w.torch[0, :3].cpu().numpy().copy() for n, o in neighbors.items()}
    hold_offsets = []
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
            if seg.name in ("a_lift", "a_pull", "a_swing_up", "a_swing_down", "a_insert"):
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
            )
        )
    bp, br = book_pose()
    yaw = br.as_euler("xyz", degrees=True)
    spine_y = bp[1] + book_geo.depth / 2  # the book now faces the aisle (+Y)
    hold_offsets = np.array(hold_offsets)
    slip = float(np.linalg.norm(hold_offsets - hold_offsets[0], axis=1).max()) if len(hold_offsets) else None
    nb_move = {
        n: float(np.linalg.norm(o.data.root_link_pose_w.torch[0, :3].cpu().numpy() - nb_start[n]))
        for n, o in neighbors.items()
    }
    checks = {
        "lateral_error_mm": abs(bp[0] - layout.slot_x) * 1000,
        "spine_error_mm": abs(spine_y - layout.spine_y) * 1000,
        "seated_error_mm": abs(bp[2] - book_geo.height / 2 - layout.board_z) * 1000,
        "tilt_deg": float(max(abs(yaw[0]), abs(yaw[1]))),
        "yaw_from_aisle_deg": float(abs(((yaw[2] - 180) + 180) % 360 - 180)),
        "max_hand_slip_mm": None if slip is None else slip * 1000,
        "max_neighbor_motion_mm": max(nb_move.values()) * 1000 if nb_move else 0.0,
    }
    limits = {
        "lateral_error_mm": 10,
        "spine_error_mm": 10,
        "seated_error_mm": 5,
        "tilt_deg": 5,
        "yaw_from_aisle_deg": 5,
        "max_hand_slip_mm": 10,
        "max_neighbor_motion_mm": 5,
    }
    passed = {k: v is not None and v < limits[k] for k, v in checks.items()}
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
    """Render OUTPUT_DIR/states.npz of a physics run into shelving.mp4 without running physics.

    The stage is built as in the physics run but the timeline never plays: every frame authors the link
    transforms from the recorded joint angles (forward kinematics of the USD joints) and the recorded book
    poses, then the replicator orchestrator renders it.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation

    import isaaclab.sim as sim_utils
    from pxr import Gf, UsdGeom

    from isaaclab_arena_examples.library.dual_arm.kinematics import load_arm
    from isaaclab_arena_examples.library.dual_arm.shelving_scene import ShelfLayout, create_shelving_room

    data = np.load(args.output_dir / "states.npz")
    names = [str(n) for n in data["joint_names"]]
    nb_names = [str(n) for n in data["neighbor_names"]]
    robot_usd = args.robot_dir / "dual_arm_proto.usd"
    layout = ShelfLayout() if args.slot_x is None else ShelfLayout(slot_x=args.slot_x, center_x=args.slot_x)
    arms = [load_arm(robot_usd, "armA"), load_arm(robot_usd, "armB")]

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=args.dt, device="cpu", use_fabric=False))
    light = sim_utils.DomeLightCfg(intensity=900.0, color=(1.0, 0.97, 0.92))
    light.func("/World/Light/Dome", light)
    sun = sim_utils.DistantLightCfg(intensity=1800.0, angle=2.0)
    sun_rot = Rotation.from_euler("xyz", (-35, 25, 30), degrees=True).as_quat()  # (x, y, z, w)
    sun.func("/World/Light/Sun", sun, orientation=tuple(float(v) for v in sun_rot))
    neighbor_cfgs, _ = create_shelving_room(sim_utils, layout)
    for cfg in neighbor_cfgs.values():
        cfg.spawn.func(cfg.prim_path, cfg.spawn, translation=cfg.init_state.pos)
    robot_cfg = sim_utils.UsdFileCfg(usd_path=str(robot_usd))
    robot_cfg.func("/World/Robot", robot_cfg)
    objects = sim_utils.UsdFileCfg(usd_path=str(args.robot_dir / "objects.usd"))
    objects.func("/World/CartObjects", objects)
    recorder = Recorder(sim, args.size, VIEWS, args.output_dir / "shelving.mp4", args.fps, kinematic=args.app_updates)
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
        """Author a world pose (parents are at the origin); ``rot`` is a 3x3 matrix or (x, y, z, w)."""
        x, y, z, w = Rotation.from_matrix(rot).as_quat() if np.ndim(rot) == 2 else rot
        translate, orient = pose_ops(path)
        translate.Set(Gf.Vec3d(*map(float, pos)))
        orient.Set(Gf.Quatd(float(w), float(x), float(y), float(z)))

    idx = {n: i for i, n in enumerate(names)}
    print(f"[shelving] rendering {len(data['q'])} frames", flush=True)
    count = len(data["q"]) if args.max_frames is None else min(args.max_frames, len(data["q"]))
    stride = max(1, len(data["q"]) // count) if args.max_frames else 1
    for k in range(0, stride * count, stride):
        q = data["q"][k]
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
