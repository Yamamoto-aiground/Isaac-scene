# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Plan the book-shelving motion of the dual-arm book cart as joint-space segments.

armA takes the book from the cart's middle bin with a diagonal grip on the spine-top corner, turns it to
face the aisle and slides it into the empty slot of the shelf row. armB then pushes the spine flush with
the row. Straight tool moves are solved as dense IK samples seeded by the previous sample, so the joint
path follows the straight line; free moves interpolate joints between solved poses.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from scipy.spatial.transform import Rotation, Slerp

from isaaclab_arena_examples.library.dual_arm.kinematics import ArmChain
from isaaclab_arena_examples.library.dual_arm.shelving_scene import ShelfLayout

FINGER_OPEN = 0.032
"""Per-finger opening for the approach (64 mm between the pads for the 50 mm book) [m]."""
FINGER_SQUEEZE = 0.008
"""Commanded finger travel past the book faces; the drive pushes about 3000 N/m x this [m]."""


@dataclass(frozen=True)
class BookGeometry:
    """The cart book (component 794, the thick book in the middle of the bin) after it settles, robot frame [m]."""

    center_x: float = -0.0378
    spine_y: float = 0.1024
    depth: float = 0.127
    thickness: float = 0.050
    height: float = 0.188
    bottom_z: float = 0.792

    @property
    def top_z(self) -> float:
        return self.bottom_z + self.height


@dataclass
class Segment:
    """One phase of the motion with per-arm joint waypoints sampled uniformly in time."""

    name: str
    duration: float
    arm_a: np.ndarray
    """(N, 6) armA joint targets [rad]."""
    arm_b: np.ndarray
    """(N, 6) armB joint targets [rad]."""
    finger_a: tuple[float, float]
    """armA per-finger target at the start and end [m]."""
    finger_b: tuple[float, float]
    """armB per-finger target at the start and end [m]."""
    hold: float = 0.0
    """Seconds to hold the final targets after the motion."""
    notes: dict = field(default_factory=dict)

    def targets(self, t: float):
        """Return (armA, armB, fingerA, fingerB) targets at time ``t`` into the segment."""
        a = min(1.0, max(0.0, t / self.duration)) if self.duration > 0 else 1.0
        s = a * a * (3 - 2 * a)

        def sample(path):
            u = s * (len(path) - 1)
            i = min(int(u), len(path) - 2) if len(path) > 1 else 0
            if len(path) == 1:
                return path[0]
            return path[i] + (path[i + 1] - path[i]) * (u - i)

        fa = self.finger_a[0] + (self.finger_a[1] - self.finger_a[0]) * s
        fb = self.finger_b[0] + (self.finger_b[1] - self.finger_b[0]) * s
        return sample(self.arm_a), sample(self.arm_b), fa, fb


def tool_rotation(direction, closing) -> np.ndarray:
    """Return the TCP orientation whose tool axis points along ``direction`` and fingers open along ``closing``.

    At rest the tool axis is -Y and finger2 opens along +X, so the columns are (closing, -direction, z).
    """
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    x = np.asarray(closing, float)
    x = x - np.dot(x, d) * d
    x = x / np.linalg.norm(x)
    return np.column_stack([x, -d, np.cross(x, -d)])


class PlanningError(RuntimeError):
    pass


class Planner:
    """Solve tool poses into joint paths for one arm, keeping branch continuity."""

    def __init__(self, arm: ArmChain, seed: int = 0):
        self.arm = arm
        rng = np.random.default_rng(seed)
        self.random_seeds = [rng.uniform(arm.lower, arm.upper) for _ in range(80)]

    def solve(self, position, rotation, near=None):
        seeds = ([near] if near is not None else []) + [np.zeros(6)] + self.random_seeds
        q = self.arm.ik(position, rotation, seeds)
        if q is None:
            raise PlanningError(f"{self.arm.arm}: no IK for {np.round(position, 3).tolist()}")
        return q

    def solutions(self, position, rotation, tol=0.05):
        """Return the distinct IK solutions found from all seeds."""
        out = []
        for seed in [np.zeros(6)] + self.random_seeds:
            q = self.arm.ik(position, rotation, [seed])
            if q is not None and not any(np.abs(q - o).max() < tol for o in out):
                out.append(q)
        if not out:
            raise PlanningError(f"{self.arm.arm}: no IK for {np.round(position, 3).tolist()}")
        return out

    def nearest(self, position, rotation, q_from):
        """Return the IK solution with the smallest largest joint change from ``q_from``."""
        return min(self.solutions(position, rotation), key=lambda q: np.abs(q - q_from).max())

    def line(self, q_start, position, rotation, step=0.005, max_joint_step=np.radians(6)):
        """Return a joint path from ``q_start`` moving the TCP straight to a pose (orientation slerped)."""
        p0, r0 = self.arm.tcp_pose(q_start)
        position = np.asarray(position, float)
        angle = np.linalg.norm(Rotation.from_matrix(rotation @ r0.T).as_rotvec())
        n = max(2, int(np.ceil(max(np.linalg.norm(position - p0) / step, angle / np.radians(3)))) + 1)
        slerp = Slerp([0, 1], Rotation.from_matrix([r0, rotation]))
        path = [np.asarray(q_start, float)]
        for a in np.linspace(0, 1, n)[1:]:
            q = self.arm.ik(p0 + (position - p0) * a, slerp([a]).as_matrix()[0], [path[-1]])
            if q is None or np.abs(q - path[-1]).max() > max_joint_step:
                raise PlanningError(f"{self.arm.arm}: straight move breaks at {a:.2f} toward {np.round(position, 3)}")
            path.append(q)
        return np.array(path)


def hold(q, n=1):
    return np.repeat(np.asarray(q, float)[None], n, axis=0)


def joint_move(q0, q1, n=2):
    return np.linspace(np.asarray(q0, float), np.asarray(q1, float), n)


B_PARK = np.radians([-60.0, -170.0, -180.0, 0.0, 0.0, 0.0])
"""armB stretched down beside the cart, clear of armA's whole transfer (found by a grid search with clearance.py)."""
B_PARK_ROUTE = np.radians([
    [0.0, 0.0, -60.0, 0.0, 0.0, 0.0],
    [-60.0, -60.0, -60.0, 0.0, 0.0, 0.0],
    [-60.0, -170.0, -90.0, 0.0, 0.0, 0.0],
])
"""Joint waypoints from rest to B_PARK: swing out bent so the forearm stays off the cart frame and the shelf."""
VIA = (-0.06, -0.25, 1.20, 0.5)
"""Transfer via point: TCP position above the gap between the shoulders and the fraction of the book turn there."""
VIA_SEED = np.radians([-101.0, -45.0, -93.0, 78.0, -9.0, -5.0])
"""IK seed that picks the elbow-up branch at the via point."""


def plan_arm_a(
    pa: Planner,
    layout: ShelfLayout,
    book: BookGeometry,
    *,
    insert_x: float,
    grip_angle_deg: float = -30.0,
    turn_deg: float = 180.0,
    via: tuple[float, float, float, float] = VIA,
    via_seed: np.ndarray = VIA_SEED,
    wait_offset=None,
) -> dict:
    """Return armA's joint paths for picking the cart book and inserting it at ``insert_x`` of the shelf row.

    ``via`` is the transfer via point (TCP position and the fraction of the book turn there) and ``via_seed``
    the IK seed that picks its branch. With ``wait_offset`` the transfer ends that far from the insertion start and
    a straight ``descend`` path brings the book from there to it (``descend`` is then a path, else None). The keys are the path names used by the segments (``approach``,
    ``lift``, ...), plus the key tool poses.
    """
    a = np.radians(grip_angle_deg)
    d_pick = np.array([0.0, np.cos(a), np.sin(a)])  # into the bin, down
    r_pick = tool_rotation(d_pick, (-1, 0, 0))
    r_place = Rotation.from_euler("z", turn_deg, degrees=True).as_matrix() @ r_pick
    d_place = r_place @ np.array([0.0, -1.0, 0.0])

    corner = np.array([book.center_x, book.spine_y, book.top_z])
    grip = corner + d_pick * 0.030
    q_grip = pa.solve(grip, r_pick)
    q_pre = pa.line(q_grip, grip - d_pick * 0.06, r_pick)[-1]
    approach = pa.line(q_pre, grip, r_pick)
    q_grip = approach[-1]
    # Lift inside the bin (the shelf plank above is 84 mm over the book top), then pull clear of the bin.
    lifted = grip + [0, 0, 0.07]
    lift = pa.line(q_grip, lifted, r_pick)
    pulled = lifted + [0, -(book.depth + 0.06), 0]
    pull = pa.line(lift[-1], pulled, r_pick)

    # Shelf side: the book slides in 12 mm above the board and stops with the spine 55 mm proud of the row,
    # so the fingertips stay in front of the neighbours.
    spine_pre = layout.spine_y + 0.055
    place_corner = np.array([insert_x, spine_pre, layout.board_z + book.height + 0.004])
    insert_end = place_corner + d_place * 0.030
    insert_start = insert_end + np.array([0.0, 0.10, 0.012])

    # Transfer: joint moves through a via point above the gap between the shoulders, turning the book on
    # the way (checked offline for clearance with clearance.py).
    via, via_turn = np.array(via[:3]), via[3]
    r_via = Slerp([0, 1], Rotation.from_matrix([r_pick, r_place]))([via_turn]).as_matrix()[0]
    q_via = pa.solve(via, r_via, near=via_seed)
    swing_up = joint_move(pull[-1], q_via, 25)
    descend_path = None
    if wait_offset is not None:
        q_high = pa.solve(insert_start + np.asarray(wait_offset, float), r_place, near=q_via)
        swing_down = joint_move(q_via, q_high, 25)
        descend_path = pa.line(q_high, insert_start, r_place)
        q_start = descend_path[-1]
    else:
        q_start = pa.solve(insert_start, r_place, near=q_via)
        swing_down = joint_move(q_via, q_start, 25)
    insert = pa.line(q_start, insert_end, r_place)
    retreat = pa.line(insert[-1], insert_end - d_place * 0.05 + [0, 0, 0.04], r_place)

    # armA pushes the spine flush with its closed fingertips, below mid height so the book does not tip.
    tip = 0.022  # TCP to fingertip along the tool axis
    push_z = layout.board_z + 0.07
    push_start = np.array([insert_x, spine_pre + 0.03, push_z]) - d_place * tip
    push_end = np.array([insert_x, layout.spine_y - 0.002, push_z]) - d_place * tip
    to_push = pa.line(retreat[-1], push_start, r_place, max_joint_step=np.radians(10))
    push = pa.line(to_push[-1], push_end, r_place)
    push_back = pa.line(push[-1], push_end + [0, 0.04, 0.02], r_place)

    return dict(
        q_pre=q_pre,
        q_grip=q_grip,
        q_via=q_via,
        approach=approach,
        lift=lift,
        pull=pull,
        swing_up=swing_up,
        swing_down=swing_down,
        descend=descend_path,
        insert=insert,
        retreat=retreat,
        to_push=to_push,
        push=push,
        push_back=push_back,
        corner=corner,
        grip=grip,
        via=via,
        place_corner=place_corner,
        insert_end=insert_end,
        push_end=push_end,
        spine_pre=spine_pre,
    )


def plan_shelving(
    arm_a: ArmChain,
    arm_b: ArmChain,
    layout: ShelfLayout,
    book: BookGeometry = BookGeometry(),
    *,
    grip_angle_deg: float = -30.0,
    turn_deg: float = 180.0,
    speed: float = 1.0,
):
    """Return the shelving segments and the key tool poses.

    armB first folds itself down beside its shoulder. armA grips the spine-top corner of the cart book, lifts
    and pulls it out of the bin, swings it over the gap between the shoulders while turning it to face the
    aisle, and slides it into the slot, leaving the spine proud. armA lets go, closes its fingers, pushes
    the spine flush with the row and goes back to rest; armB then comes back to rest.

    Args:
        arm_a: armA chain (takes and inserts the book).
        arm_b: armB chain (parks out of armA's way).
        layout: Working shelf layout.
        book: The cart book.
        grip_angle_deg: Tool pitch below horizontal for the corner grip (negative is down).
        turn_deg: Yaw of the book between the bin and the shelf.
        speed: Duration divisor.

    Returns:
        List of segments and a dict of planning metadata.
    """
    pa = Planner(arm_a)
    rest = np.zeros(6)
    a_paths = plan_arm_a(pa, layout, book, insert_x=layout.slot_x, grip_angle_deg=grip_angle_deg, turn_deg=turn_deg)
    q_pre, q_grip = a_paths["q_pre"], a_paths["q_grip"]
    approach, lift, pull = a_paths["approach"], a_paths["lift"], a_paths["pull"]
    swing_up, swing_down, insert = a_paths["swing_up"], a_paths["swing_down"], a_paths["insert"]
    retreat, to_push, push, push_back = a_paths["retreat"], a_paths["to_push"], a_paths["push"], a_paths["push_back"]
    corner, grip, via = a_paths["corner"], a_paths["grip"], a_paths["via"]
    place_corner, insert_end, push_end = a_paths["place_corner"], a_paths["insert_end"], a_paths["push_end"]
    spine_pre = a_paths["spine_pre"]

    f_closed = max(0.0, book.thickness / 2 - FINGER_SQUEEZE)
    k = 1.0 / speed
    park_route = np.vstack([rest, B_PARK_ROUTE, B_PARK])
    park = B_PARK.copy()
    segs = [
        Segment("settle", 1.0, hold(rest), hold(rest), (0, 0), (0, 0), hold=0.5),
        Segment("b_park", 4.0 * k, hold(rest), park_route, (0, 0), (0, 0)),
        Segment("a_reach", 4.0 * k, joint_move(rest, q_pre, 10), hold(park), (0, FINGER_OPEN), (0, 0)),
        Segment("a_approach", 2.0 * k, approach, hold(park), (FINGER_OPEN, FINGER_OPEN), (0, 0)),
        Segment("a_close", 1.0, hold(q_grip), hold(park), (FINGER_OPEN, f_closed), (0, 0), hold=0.8),
        Segment("a_lift", 1.5 * k, lift, hold(park), (f_closed, f_closed), (0, 0)),
        Segment("a_pull", 3.0 * k, pull, hold(park), (f_closed, f_closed), (0, 0)),
        Segment("a_swing_up", 3.0 * k, swing_up, hold(park), (f_closed, f_closed), (0, 0)),
        Segment("a_swing_down", 3.0 * k, swing_down, hold(park), (f_closed, f_closed), (0, 0)),
        Segment("a_insert", 3.0 * k, insert, hold(park), (f_closed, f_closed), (0, 0), hold=0.5),
        Segment("a_release", 1.0, hold(insert[-1]), hold(park), (f_closed, FINGER_OPEN), (0, 0), hold=0.5),
        Segment("a_retreat", 1.5 * k, retreat, hold(park), (FINGER_OPEN, FINGER_OPEN), (0, 0)),
        Segment("a_to_push", 2.0 * k, to_push, hold(park), (FINGER_OPEN, 0), (0, 0)),
        Segment("a_push", 3.0 * k, push, hold(park), (0, 0), (0, 0), hold=0.5),
        Segment("a_push_back", 1.0 * k, push_back, hold(park), (0, 0), (0, 0)),
        Segment("a_home", 3.0 * k, joint_move(push_back[-1], rest, 10), hold(park), (0, 0), (0, 0)),
        Segment("b_home", 4.0 * k, hold(rest), park_route[::-1], (0, 0), (0, 0), hold=1.0),
    ]
    meta = dict(
        grip_angle_deg=grip_angle_deg,
        turn_deg=turn_deg,
        finger_closed_m=f_closed,
        pick_corner=corner.tolist(),
        grip_tcp=grip.tolist(),
        via_tcp=via.tolist(),
        place_corner=place_corner.tolist(),
        insert_end_tcp=insert_end.tolist(),
        push_end_tcp=push_end.tolist(),
        spine_pre_y=spine_pre,
        spine_target_y=layout.spine_y,
    )
    return segs, meta
