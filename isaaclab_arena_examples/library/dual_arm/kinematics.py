# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Forward and inverse kinematics of one dual-arm-prototype arm, read from the stl2usd robot USD.

The stl2usd robot keeps every link frame parallel to the world at rest, with its origin at the parent joint.
A joint therefore moves its child by a rotation (or slide) about an axis fixed in the parent link frame.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from scipy.spatial.transform import Rotation

ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
TCP_BACK_FROM_TIP = 0.022
"""TCP distance behind the closed fingertips, at the middle of the gripping band [m]."""


@dataclass(frozen=True)
class JointFrame:
    name: str
    """Full joint name, e.g. ``armB_joint3``."""
    origin: np.ndarray
    """Joint position in the parent link frame [m]."""
    axis: np.ndarray
    """Unit joint axis in the parent link frame."""
    lower: float
    """Lower limit [rad]."""
    upper: float
    """Upper limit [rad]."""


@dataclass(frozen=True)
class ArmChain:
    """Six revolute joints from the robot base to the wrist flange, plus the gripper TCP."""

    arm: str
    """Arm prefix, ``armA`` or ``armB``."""
    base: np.ndarray
    """Base link origin in the robot frame [m]."""
    joints: tuple[JointFrame, ...]
    """The six arm joints from the base outwards."""
    tcp: np.ndarray
    """TCP in the last link frame [m]."""
    finger_axis: np.ndarray
    """Opening direction of ``<arm>_finger2`` in the last link frame."""
    finger_origin: np.ndarray
    """Finger joint position in the last link frame [m]."""

    @property
    def names(self) -> list[str]:
        return [j.name for j in self.joints]

    @property
    def lower(self) -> np.ndarray:
        return np.array([j.lower for j in self.joints])

    @property
    def upper(self) -> np.ndarray:
        return np.array([j.upper for j in self.joints])

    def frames(self, q) -> list[np.ndarray]:
        """Return the 4x4 world transforms of the six moving links for joint angles ``q``."""
        out, t = [], np.eye(4)
        t[:3, 3] = self.base
        for joint, angle in zip(self.joints, q):
            step = np.eye(4)
            step[:3, 3] = joint.origin
            step[:3, :3] = Rotation.from_rotvec(joint.axis * angle).as_matrix()
            t = t @ step
            out.append(t)
        return out

    def tcp_pose(self, q) -> tuple[np.ndarray, np.ndarray]:
        """Return TCP position and orientation (3x3) for joint angles ``q``."""
        t = self.frames(q)[-1]
        return t[:3, :3] @ self.tcp + t[:3, 3], t[:3, :3]

    def jacobian(self, q) -> np.ndarray:
        """Return the 6x6 geometric Jacobian (linear rows first) of the TCP."""
        frames = self.frames(q)
        p, _ = self.tcp_pose(q)
        jac = np.zeros((6, 6))
        prev = np.eye(4)
        prev[:3, 3] = self.base
        for i, joint in enumerate(self.joints):
            # The joint axis and position are fixed in the parent frame.
            parent = prev if i == 0 else frames[i - 1]
            axis = parent[:3, :3] @ joint.axis
            pos = parent[:3, :3] @ joint.origin + parent[:3, 3]
            jac[:3, i] = np.cross(axis, p - pos)
            jac[3:, i] = axis
        return jac

    def ik(self, position, rotation, seeds, tol_m=5e-4, tol_rad=5e-3, orientation_weight=0.15):
        """Return joint angles reaching a TCP pose within the limits, or None.

        Args:
            position: Target TCP position [m].
            rotation: Target TCP orientation (3x3).
            seeds: Initial joint vectors, tried in order; the first converged answer wins.
            tol_m: Position tolerance.
            tol_rad: Orientation tolerance.
            orientation_weight: Metres per radian when mixing the two errors.

        Returns:
            Joint angles [rad] or None.
        """
        from scipy.optimize import least_squares

        position = np.asarray(position, float)
        rotation = np.asarray(rotation, float)
        lo, hi = self.lower, self.upper

        def residual(q):
            p, r = self.tcp_pose(q)
            rot = Rotation.from_matrix(rotation @ r.T).as_rotvec()
            return np.concatenate([position - p, orientation_weight * rot])

        def jac(q):
            j = self.jacobian(q)
            return -np.vstack([j[:3], orientation_weight * j[3:]])

        for seed in seeds:
            q0 = np.clip(np.asarray(seed, float), lo + 1e-9, hi - 1e-9)
            sol = least_squares(residual, q0, jac=jac, bounds=(lo, hi), xtol=1e-10, ftol=1e-12, max_nfev=200)
            err = residual(sol.x)
            if np.linalg.norm(err[:3]) < tol_m and np.linalg.norm(err[3:]) / orientation_weight < tol_rad:
                return sol.x
        return None


def load_arm(robot_usd: str, arm: str = "armB") -> ArmChain:
    """Read one arm's joint frames and gripper geometry from the stl2usd robot USD.

    Args:
        robot_usd: Path of ``dual_arm_proto.usd``.
        arm: ``armA`` or ``armB``.

    Returns:
        The arm chain in the robot frame (the robot root at the origin).
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(robot_usd))
    root = stage.GetDefaultPrim()
    joints = {}
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.PrismaticJoint):
            joints[prim.GetName()] = prim

    def link_origin(path) -> np.ndarray:
        xf = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        return np.array(xf.ExtractTranslation())

    def frame(name) -> tuple[JointFrame, str, str]:
        joint = UsdPhysics.Joint(joints[name])
        rot = joint.GetLocalRot0Attr().Get()
        axis = np.array(Gf.Rotation(rot).TransformDir(Gf.Vec3d(1, 0, 0)))
        lower = joints[name].GetAttribute("physics:lowerLimit").Get()
        upper = joints[name].GetAttribute("physics:upperLimit").Get()
        scale = np.pi / 180 if joints[name].IsA(UsdPhysics.RevoluteJoint) else 1.0
        jf = JointFrame(
            name,
            np.array(joint.GetLocalPos0Attr().Get(), float),
            axis / np.linalg.norm(axis),
            float(lower) * scale,
            float(upper) * scale,
        )
        return jf, str(joint.GetBody0Rel().GetTargets()[0]), str(joint.GetBody1Rel().GetTargets()[0])

    chain, parent_path, last_path = [], None, None
    for short in ARM_JOINTS:
        jf, parent, child = frame(f"{arm}_{short}")
        chain.append(jf)
        parent_path = parent_path or parent
        last_path = child
    finger, _, finger_path = frame(f"{arm}_finger2")
    flange = link_origin(last_path)
    # Closed fingertips: the farthest finger-collision point along the wrist roll axis (outwards).
    roll_axis = chain[-1].axis * np.sign(np.dot(chain[-1].axis, finger.origin))
    tip = 0.0
    for prim in Usd.PrimRange(stage.GetPrimAtPath(finger_path)):
        if prim.IsA(UsdGeom.Mesh) and "collisions" in str(prim.GetPath()):
            xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            points = np.array([xf.Transform(Gf.Vec3d(*p)) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()])
            tip = max(tip, float(((points - flange) @ roll_axis).max()))
    tcp = (tip - TCP_BACK_FROM_TIP) * roll_axis + finger.origin - np.dot(finger.origin, roll_axis) * roll_axis
    return ArmChain(arm, link_origin(parent_path), tuple(chain), tcp, finger.axis, finger.origin)
