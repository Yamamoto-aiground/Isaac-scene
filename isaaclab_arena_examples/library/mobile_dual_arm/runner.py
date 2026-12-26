# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run motion segments on the two-wheeled robot with PhysX, record the states, and render them afterwards.

The physics run saves every video frame's state (all robot body poses and the moving books) to ``states.npz``.
Rendering happens afterwards in a separate Kit process with the timeline stopped: the recorded poses are
authored on the USD and the replicator renders them (capturing RTX frames while PhysX plays stalls the
orchestrator, as in the dual-arm cart demo).
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from scipy.spatial.transform import Rotation

from isaaclab_arena_examples.library.dual_arm.cameras import (
    CV_TO_USD,
    FINGERTIP,
    HAND_TO_LINK6,
    REBOT_FINGERTIPS_IN_HAND,
    REBOT_T_HAND_CAMERA,
    WRIST_INTRINSICS,
    look_at,
)
from isaaclab_arena_examples.library.dual_arm.kinematics import ArmChain
from isaaclab_arena_examples.library.mobile_dual_arm.robot import ARMS, LIFT_JOINT, WHEEL_JOINTS

CART_TO_2WHEEL = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
"""Link axes of the dual-arm cart's arms in this robot's link axes (its arms are turned -90 degrees about Z)."""
CHEST_IN_LIFT = look_at((-0.08, 0.0, 0.30), (-0.68, 0.0, 0.06))
"""Chest camera between and above the shoulders on the lift carriage (it rides with the arms), looking down at
the bookcase in front, in the lift link frame (the shoulders are 0.13 m above the lift origin)."""
CHEST_INTRINSICS = dict(width=640, height=480, fx=300.0, fy=300.0)
"""Chest camera intrinsics [px]: a wide view (94 degrees across) of both hands and the shelf."""
BASE_IN_ROBOT_INV = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, -0.1], [0, 0, 0, 1.0]])
"""Robot frame (on the floor) to the base link frame (its origin is 0.1 m above the floor)."""
PARK_STIFFNESS = 3000.0
"""Wheel position gain while parked [N m/rad] (the brake)."""


@dataclass(frozen=True)
class TrackView:
    """A world camera at a fixed eye that turns smoothly to keep the robot in view, as a camera operator would."""

    eye: tuple
    """Camera position (world) [m]."""
    target: tuple
    """Where it looks with ``follow`` 0 (world) [m]."""
    follow: float = 0.5
    """How far the aim moves from ``target`` towards the robot (0: fixed, 1: on the robot)."""
    lag: float = 1.5
    """Time constant of the aim [s]."""
    intrinsics: dict | None = None
    """Intrinsics as for ``Recorder`` (None: the default field of view)."""
    size: tuple | None = None
    """(width, height) of the view [px] (None: the common size)."""


TRACK_HEIGHT = 0.8
"""Height above the robot's floor the tracking cameras aim at [m]."""


def wrist_camera_in_link6(chain: ArmChain) -> np.ndarray:
    """Return the wrist camera pose (USD camera axes) in link6 of one arm, mounted as on the reBot."""
    hand_to_link6 = CART_TO_2WHEEL @ HAND_TO_LINK6
    tool = -CART_TO_2WHEEL @ np.array([0.0, 1.0, 0.0])  # the cart's tool axis was -Y
    tips = chain.tcp + FINGERTIP * tool
    out = np.eye(4)
    out[:3, :3] = hand_to_link6 @ REBOT_T_HAND_CAMERA[:3, :3] @ CV_TO_USD
    out[:3, 3] = tips + hand_to_link6 @ (REBOT_T_HAND_CAMERA[:3, 3] - REBOT_FINGERTIPS_IN_HAND)
    return out


def pose_matrix(pose7) -> np.ndarray:
    """Return the 4x4 matrix of a (x, y, z, qx, qy, qz, qw) pose."""
    out = np.eye(4)
    out[:3, :3] = Rotation.from_quat(pose7[3:7]).as_matrix()
    out[:3, 3] = pose7[:3]
    return out


class Runner:
    """Command the robot, step PhysX and record states."""

    def __init__(self, sim, robot, books: dict, dt: float, fps: int, chains: dict[str, ArmChain]):
        """Wrap a reset simulation.

        Args:
            sim: Simulation context (after ``sim.reset()``).
            robot: The robot Articulation.
            books: {name: RigidObject} of the moving books.
            dt: Physics step [s].
            fps: Recorded frames per second.
            chains: {arm: chain at lift 0}.
        """
        import torch

        self.torch, self.sim, self.robot, self.books, self.dt, self.chains = torch, sim, robot, books, dt, chains
        self.names = list(robot.joint_names)
        idx = {n: i for i, n in enumerate(self.names)}
        self.ia = {arm: [idx[j.name] for j in chains[arm].joints] for arm in ARMS}
        self.if_ = {arm: [idx[f"{arm}_finger1"], idx[f"{arm}_finger2"]] for arm in ARMS}
        self.ilift = idx[LIFT_JOINT]
        self.iw = [idx[n] for n in WHEEL_JOINTS]
        self.body_names = list(robot.body_names)
        self.link6 = {arm: self.body_names.index(f"{arm}_link6") for arm in ARMS}
        self.ibase = self.body_names.index("base")
        self.steps_per_frame = max(1, round(1 / (dt * fps)))
        self.step_count = 0
        self.frames: list[dict] = []
        self.phase = ""
        self.q_target = robot.data.joint_pos.torch[0].clone()
        self.v_target = torch.zeros(len(self.names))
        self.wheel_damping = robot.data.joint_damping.torch[0, self.iw].clone()
        self.parked = False
        self.park()

    # --- commands --------------------------------------------------------------------------------------------
    def set_arm_targets(self, qs: dict, fs: dict, lift: float | None = None):
        t = self.torch
        for arm, q in qs.items():
            self.q_target[self.ia[arm]] = t.as_tensor(np.asarray(q, float), dtype=t.float32)
        for arm, f in fs.items():
            self.q_target[self.if_[arm]] = float(f)
        if lift is not None:
            self.q_target[self.ilift] = float(lift)

    def park(self):
        """Hold the wheels where they are (position drive on the wheels)."""
        t = self.torch
        q = self.robot.data.joint_pos.torch[0]
        self.q_target[self.iw] = q[self.iw]
        self.v_target[self.iw] = 0.0
        self.robot.write_joint_stiffness_to_sim_index(stiffness=t.full((1, 2), PARK_STIFFNESS), joint_ids=self.iw)
        self.parked = True

    def drive(self, rates):
        """Turn the wheels at ``rates`` (wheel_px, wheel_nx) [rad/s] (velocity drive, the brake off)."""
        t = self.torch
        if self.parked:
            self.robot.write_joint_stiffness_to_sim_index(stiffness=t.zeros((1, 2)), joint_ids=self.iw)
            self.parked = False
        self.v_target[self.iw] = t.as_tensor(np.asarray(rates, float), dtype=t.float32)

    # --- stepping ----------------------------------------------------------------------------------------------
    def step(self):
        robot = self.robot
        robot.set_joint_position_target_index(target=self.q_target[None])
        robot.set_joint_velocity_target_index(target=self.v_target[None])
        robot.write_data_to_sim()
        self.sim.step(render=False)
        robot.update(self.dt)
        for b in self.books.values():
            b.update(self.dt)
        self.step_count += 1
        if self.step_count % self.steps_per_frame == 0:
            self.record()

    def run_segment(self, seg, on_step=None):
        """Track a motion Segment (and hold its end); ``on_step()`` runs after every physics step."""
        self.phase = seg.name
        n = max(1, int(round((seg.duration + seg.hold) / self.dt)))
        for k in range(n):
            qs, fs, lift = seg.targets((k + 1) * self.dt)
            self.set_arm_targets(qs, fs, lift)
            self.step()
            if on_step:
                on_step()

    def wait(self, seconds: float, phase: str | None = None):
        self.phase = phase or self.phase
        for _ in range(max(1, int(round(seconds / self.dt)))):
            self.step()

    # --- state -------------------------------------------------------------------------------------------------
    def joint_pos(self) -> np.ndarray:
        return self.robot.data.joint_pos.torch[0].cpu().numpy()

    def body_poses(self) -> np.ndarray:
        return self.robot.data.body_link_pose_w.torch[0].cpu().numpy()

    def base_pose(self) -> tuple[float, float, float]:
        """Return the robot's (x, y, yaw) on the floor."""
        p = self.body_poses()[self.ibase]
        yaw = Rotation.from_quat(p[3:7]).as_euler("xyz")[2]
        return float(p[0]), float(p[1]), float(yaw)

    def base_tilt_deg(self) -> float:
        p = self.body_poses()[self.ibase]
        return float(np.degrees(np.arccos(np.clip(Rotation.from_quat(p[3:7]).apply([0, 0, 1])[2], -1, 1))))

    def tcp_w(self, arm) -> tuple[np.ndarray, np.ndarray]:
        p = self.body_poses()[self.link6[arm]]
        rot = Rotation.from_quat(p[3:7]).as_matrix()
        return p[:3] + rot @ self.chains[arm].tcp, rot

    def book_pose(self, name) -> np.ndarray:
        return self.books[name].data.root_link_pose_w.torch[0].cpu().numpy().copy()

    def record(self):
        self.frames.append(
            dict(
                t=self.step_count * self.dt,
                phase=self.phase,
                bodies=self.body_poses().copy(),
                books={n: self.book_pose(n) for n in self.books},
                q=self.joint_pos().copy(),
            )
        )

    def save(self, path):
        """Write the recorded frames to ``states.npz``."""
        names = sorted(self.books)
        np.savez_compressed(
            path,
            t=np.array([f["t"] for f in self.frames]),
            phase=np.array([f["phase"] for f in self.frames]),
            bodies=np.array([f["bodies"] for f in self.frames]),
            books=np.array([[f["books"][n] for n in names] for f in self.frames]).reshape(
                len(self.frames), len(names), 7
            ),
            book_names=np.array(names),
            body_names=np.array(self.body_names),
            q=np.array([f["q"] for f in self.frames]),
            joint_names=np.array(self.names),
        )


def camera_views(chains, room_views: dict, follow_views: dict):
    """Return {name: (pose at the first frame or None, intrinsics)} and how each camera moves.

    Args:
        chains: {arm: chain at lift 0}.
        room_views: {name: (eye, target)} fixed in the world.
        follow_views: {name: (eye, target)} in the robot frame, moving with the robot base.

    Returns:
        (views, mounts): views as for ``Recorder``; mounts {name: (body name, 4x4 offset in that body)}.
    """
    views, mounts = {}, {}
    for arm in ARMS:
        views[f"wrist_{arm}"] = (np.eye(4), WRIST_INTRINSICS)
        mounts[f"wrist_{arm}"] = (f"{arm}_link6", wrist_camera_in_link6(chains[arm]))
    views["chest"] = (np.eye(4), CHEST_INTRINSICS)
    mounts["chest"] = ("lift", CHEST_IN_LIFT)
    for name, (eye, target) in room_views.items():
        views[name] = (look_at(eye, target), None)
    for name, (eye, target) in follow_views.items():
        views[name] = (np.eye(4), None)
        mounts[name] = ("base", BASE_IN_ROBOT_INV @ look_at(eye, target))
    return views, mounts


def render_states(
    states_path,
    out_dir,
    build_scene,
    chains,
    room_views,
    follow_views,
    videos,
    size,
    fps,
    app_updates=4,
    max_frames=None,
    track_views=None,
):
    """Render a recorded run into MP4 files with the timeline stopped.

    Args:
        states_path: ``states.npz`` of the physics run.
        out_dir: Output folder.
        build_scene: ``build_scene()`` spawns the room and the static books (called once).
        chains: {arm: chain at lift 0}.
        room_views: {name: (eye, target)} world cameras.
        follow_views: {name: (eye, target)} robot-frame cameras moving with the base.
        videos: {file name: layout} (a row of view names, or a list of rows; see ``Recorder``).
        size: (width, height) of every view.
        fps: Video frame rate.
        app_updates: App updates per frame.
        max_frames: Render only this many evenly spaced frames and save them as PNG too.
        track_views: {name: TrackView} world cameras turning to follow the robot.
    """
    from pathlib import Path

    import isaaclab.sim as sim_utils
    import omni.kit.app
    from pxr import Gf, UsdGeom

    from isaaclab_arena_examples.library.dual_arm.run_shelving import Recorder
    from isaaclab_arena_examples.library.mobile_dual_arm.robot import ROBOT_USD
    from isaaclab_arena_examples.library.mobile_dual_arm.sim_scene import make_sim

    data = np.load(states_path)
    body_names = [str(n) for n in data["body_names"]]
    book_names = [str(n) for n in data["book_names"]]
    out_dir = Path(out_dir)
    sim = make_sim(1 / 240)
    # the robot first: the scene may author extra prims under its links (the tray)
    robot_cfg = sim_utils.UsdFileCfg(usd_path=str(ROBOT_USD))
    robot_cfg.func("/World/Robot", robot_cfg)
    build_scene()
    views, mounts = camera_views(chains, room_views, follow_views)
    track_views = track_views or {}
    for name, view in track_views.items():
        views[name] = (look_at(view.eye, view.target), view.intrinsics) + ((tuple(view.size),) if view.size else ())
    recorder = Recorder(sim, size, views, {out_dir / n: v for n, v in videos.items()}, fps, kinematic=app_updates)
    for _ in range(30):
        omni.kit.app.get_app().update()
    stage = sim.stage
    ops = {}

    def set_pose(path, pose7):
        if path not in ops:
            xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
            xf.ClearXformOpOrder()
            ops[path] = (
                xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "replay"),
                xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble, "replay"),
            )
        translate, orient = ops[path]
        x, y, z, w = map(float, pose7[3:7])
        translate.Set(Gf.Vec3d(*map(float, pose7[:3])))
        orient.Set(Gf.Quatd(w, x, y, z))

    n = len(data["t"])
    count = n if max_frames is None else min(max_frames, n)
    indices = np.linspace(0, n - 1, count).round().astype(int) if max_frames else range(n)
    # bodies welded on in the physics scene (the tray) are authored under their parent link here
    shown = {name for name in body_names if stage.GetPrimAtPath(f"/World/Robot/{name}").IsValid()}
    print(f"[render] {count} frames", flush=True)
    all_bodies, times, base = data["bodies"], data["t"], body_names.index("base")
    aims, last_t = {}, None
    for k in indices:
        bodies = all_bodies[k]
        for name, pose in zip(body_names, bodies):
            if name in shown:
                set_pose(f"/World/Robot/{name}", pose)
        for name, pose in zip(book_names, data["books"][k]):
            set_pose(f"/World/Books/{name}", pose)
        for view, (body, offset) in mounts.items():
            recorder.move(view, pose_matrix(bodies[body_names.index(body)]) @ offset)
        robot = np.array([bodies[base][0], bodies[base][1], TRACK_HEIGHT])
        for name, view in track_views.items():
            goal = np.asarray(view.target, float) + view.follow * (robot - np.asarray(view.target, float))
            a = 1.0 if last_t is None else 1.0 - np.exp(-(times[k] - last_t) / view.lag)
            aims[name] = goal if last_t is None else aims[name] + a * (goal - aims[name])
            recorder.move(name, look_at(view.eye, aims[name]))
        last_t = times[k]
        img = recorder.frame()
        if max_frames:
            import imageio.v2 as imageio

            imageio.imwrite(out_dir / f"frame_{k:05d}.png", img)
        if k % 300 == 0:
            print(f"[render] frame {k}/{n}", flush=True)
    recorder.close()
