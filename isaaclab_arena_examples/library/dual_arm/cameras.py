# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Robot-mounted cameras of the dual-arm prototype: armA's wrist camera and a camera between the shoulders.

The wrist camera copies the real reBot's wrist camera (Orbbec Gemini 305): its hand-eye calibration and
intrinsics are carried over to armA's gripper, measured from the closed fingertips. Poses are 4x4 matrices in
the robot frame; a camera pose here uses the USD convention (looks along -Z, +Y up).
"""

from __future__ import annotations

import numpy as np

from isaaclab_arena_examples.library.dual_arm.kinematics import ArmChain

REBOT_T_HAND_CAMERA = np.array([
    [-0.009651, -0.44007, 0.897912, -0.101642],
    [-0.9999, -0.005028, -0.013212, 0.011856],
    [0.010329, -0.89795, -0.439977, 0.060912],
    [0.0, 0.0, 0.0, 1.0],
])
"""reBot wrist camera (OpenCV axes) in the reBot ``gripper_end`` frame (rebot-cap hand_eye.json, 2026-11-28).

``gripper_end``: +x along the fingers, +y the fingers' opening side, +z the camera side. The camera sits
above the fingers and looks 26 degrees below them.
"""
REBOT_FINGERTIPS_IN_HAND = np.array([-0.013, -0.0012, 0.0])
"""The real fingertips' middle in the reBot ``gripper_end`` frame [m]."""
WRIST_INTRINSICS = dict(width=640, height=480, fx=369.42, fy=369.46)
"""reBot wrist colour camera intrinsics [px]."""
HAND_TO_LINK6 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
"""reBot hand axes in the prototype's link6 axes: the fingers point along -Y, finger2 opens along +X."""
CV_TO_USD = np.diag([1.0, -1.0, -1.0])
"""OpenCV camera axes (+Z forward, +Y down) to USD camera axes (-Z forward, +Y up)."""
FINGERTIP = 0.022
"""TCP to the closed fingertips along the tool axis [m]."""


def wrist_camera_in_link6(arm: ArmChain) -> np.ndarray:
    """Return the wrist camera pose (USD camera axes) in ``arm``'s link6 frame, placed as on the reBot."""
    tips = arm.tcp + np.array([0.0, -FINGERTIP, 0.0])
    out = np.eye(4)
    out[:3, :3] = HAND_TO_LINK6 @ REBOT_T_HAND_CAMERA[:3, :3] @ CV_TO_USD
    out[:3, 3] = tips + HAND_TO_LINK6 @ (REBOT_T_HAND_CAMERA[:3, 3] - REBOT_FINGERTIPS_IN_HAND)
    return out


def wrist_camera_pose(arm: ArmChain, q) -> np.ndarray:
    """Return the wrist camera pose in the robot frame for ``arm``'s joint angles ``q``."""
    return arm.frames(q)[-1] @ wrist_camera_in_link6(arm)


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Return the pose of a USD camera at ``eye`` looking at ``target``."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    f = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    out = np.eye(4)
    out[:3, :3] = np.column_stack([x, np.cross(x, f), -f])
    out[:3, 3] = eye
    return out


def center_camera_pose(arm_a: ArmChain, arm_b: ArmChain, rise: float, forward: float, target) -> np.ndarray:
    """Return a camera midway between the two shoulders, ``rise`` above and ``forward`` in front of them.

    Args:
        arm_a: armA chain.
        arm_b: armB chain.
        rise: Height above the shoulder joints [m].
        forward: Distance in front of the shoulder joints, towards the shelf (-Y) [m].
        target: Point the camera looks at [m].
    """
    mid = (arm_a.joints[0].origin + arm_b.joints[0].origin) / 2
    return look_at(mid + np.array([0.0, -forward, rise]), target)
