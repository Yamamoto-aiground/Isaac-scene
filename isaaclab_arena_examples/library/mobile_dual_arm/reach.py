# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Where along a bookcase each arm can take out or put in a book, with the lift and without driving.

A book is reached when the gripper can come straight in from the aisle to the grip pose (tool level and square
to the bookcase, fingers closing along the row) and every pose on that line keeps the arm clear of the robot
body, the other arm (at rest) and the room, the bookcase boards included. Arm reach is the same at every
height relative to the shoulder, so IK is solved once per (relative height, lateral offset) and reused for every
level and lift position. Everything is in the robot frame at the work pose unless noted.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from scipy.spatial import cKDTree

from isaaclab_arena_examples.library.dual_arm.kinematics import ArmChain
from isaaclab_arena_examples.library.mobile_dual_arm.robot import (
    ARMS,
    LIFT_RANGE,
    BodyPoints,
    arm_clearance,
    arm_link_points,
    raised,
)
from isaaclab_arena_examples.library.mobile_dual_arm.shelf import (
    ShelfSpec,
    box_points,
    library_boxes,
    to_robot,
    to_world,
    work_pose,
)

GRIP_DEPTH = 0.035
"""The TCP goes this far past the spines (the fingers wrap the front of the book) [m]."""
GRIP_HEIGHT = 0.09
"""TCP height above the board [m]."""
APPROACH = 0.12
"""The straight approach starts this far out of the grip pose, towards the aisle [m]."""
FINGER_OPEN = 0.03
"""Per-finger opening during the approach [m]."""
MIN_BODY = 0.005
"""Smallest allowed gap to the robot body [m] (the folded arms rest 10 to 29 mm from it)."""
MIN_OTHER = 0.02
"""Smallest allowed gap to the other arm [m]."""
MIN_ENV = 0.01
"""Smallest allowed gap to the room and the bookcase [m]."""


@dataclass(frozen=True)
class Tool:
    """A grip orientation and where on the book the TCP goes."""

    name: str
    pitch_deg: float
    """Tool pitch about Y; 0 is level (tool along -X into the bookcase, fingers along Y, the rest orientation)
    and negative tips the fingers down."""
    grip_height: float
    """TCP height above the board [m]."""
    roll_deg: float = 0.0
    """Roll about the tool axis, applied before the pitch; 90 stacks the closed fingers upright (a thin wedge)."""
    yaw_deg: float = 0.0
    """Turn about the vertical, applied last; 180 points the tool along +X (towards the robot's own decks)."""

    @property
    def rotation(self) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        tool = Rotation.from_euler("yx", (self.pitch_deg, self.roll_deg), degrees=True)
        return (Rotation.from_euler("z", self.yaw_deg, degrees=True) * tool).as_matrix()


TOOLS = (Tool("level", 0.0, GRIP_HEIGHT), Tool("down30", -30.0, 0.14))
"""Tried in order: level, then tipped 30 degrees down onto the upper front of the book."""


def grip_x(spec: ShelfSpec) -> float:
    """Return the robot-frame x of the grip TCP at the work pose."""
    return -(spec.standoff + spec.spine_inset + GRIP_DEPTH)


@dataclass
class IKCache:
    """IK of the straight approach for one arm, keyed by (relative height index, lateral index)."""

    chain: ArmChain
    """Arm chain at lift 0."""
    rotation: np.ndarray
    """Tool orientation."""
    x: float
    """Grip TCP x [m]."""
    rel: np.ndarray
    """TCP heights relative to the arm's lift-0 base [m]."""
    ys: np.ndarray
    """Robot-frame y of the TCP [m]."""
    paths: dict = field(default_factory=dict)
    """{(i, j): (K, 6) joint path from the approach start to the grip, or None}."""

    def solve(self, i: int, j: int, seeds) -> np.ndarray | None:
        key = (i, j)
        if key not in self.paths:
            z = self.rel[i] + self.chain.base[2]
            self.paths[key] = _approach_path(self.chain, self.rotation, self.x, self.ys[j], z, seeds)
        return self.paths[key]


def _approach_path(
    chain: ArmChain,
    rotation,
    x: float,
    y: float,
    z: float,
    seeds,
    samples: int = 4,
    length=APPROACH,
    direction=(1.0, 0.0, 0.0),
):
    """Return the joint path of the straight approach to the grip pose at lift 0, or None.

    The path starts ``length`` away along ``direction`` (default +X, out of the bookcase) and has ``samples`` + 1
    poses.
    """
    out = np.asarray(direction, float) * length
    grip = chain.ik((x, y, z), rotation, seeds, tol_m=1e-3, tol_rad=1e-2)
    if grip is None:
        return None
    path = [grip]
    for a in np.linspace(0, 1, samples + 1)[1:]:
        q = chain.ik(np.array([x, y, z]) + a * out, rotation, [path[-1]], tol_m=1e-3, tol_rad=1e-2)
        if q is None or np.abs(q - path[-1]).max() > np.radians(25):
            return None
        path.append(q)
    return np.array(path[::-1])


def build_cache(chain: ArmChain, rotation, x: float, rel, ys, n_seeds: int = 10, seed: int = 0) -> IKCache:
    """Solve the approach IK over a (relative height, y) grid, seeding each cell from its solved neighbours.

    Cells that fail are retried from neighbours solved later, until a pass solves nothing new.

    Args:
        chain: Arm chain at lift 0.
        rotation: Tool orientation.
        x: Grip TCP x [m].
        rel: TCP heights relative to the lift-0 base [m].
        ys: TCP y values [m].
        n_seeds: Random seeds tried when no neighbour is solved.
        seed: Random generator seed.
    """
    rng = np.random.default_rng(seed)
    randoms = [np.zeros(6)] + [rng.uniform(chain.lower, chain.upper) for _ in range(n_seeds)]
    cache = IKCache(chain, np.asarray(rotation, float), x, np.asarray(rel, float), np.asarray(ys, float))

    def neighbours(i, j):
        keys = ((i, j - 1), (i, j + 1), (i - 1, j), (i + 1, j))
        return [cache.paths[k][-1] for k in keys if cache.paths.get(k) is not None]

    # sweep outwards from the arm's own y, so neighbours are solved first
    order_j = np.argsort(np.abs(cache.ys - chain.base[1] - chain.joints[0].origin[1]))
    for i in range(len(cache.rel)):
        for j in order_j:
            near = neighbours(i, j)
            cache.solve(i, j, near + (randoms[:3] if near else randoms))
    tried = {k for k, v in cache.paths.items() if v is None}
    while True:
        solved = 0
        for key in sorted(k for k, v in cache.paths.items() if v is None):
            near = neighbours(*key)
            if near and (key, len(near)) not in tried:
                tried.add((key, len(near)))
                cache.paths.pop(key)
                solved += cache.solve(*key, near) is not None
        if not solved:
            return cache


@dataclass(frozen=True)
class Reach:
    """Result for one arm at one target (height, y)."""

    ok: bool
    lift: float | None = None
    """Lift position used [m]."""
    q: tuple | None = None
    """Grip joint angles [rad]."""
    clearance: float | None = None
    """Smallest gap along the approach [m]."""
    blocked_by: str = ""
    """What stopped it: 'ik', 'lift', or the colliding pair."""
    tool: str = ""
    """Grip used (``Tool.name``)."""


def check_path(body: BodyPoints, chain: ArmChain, lift: float, path, other_points, env: cKDTree | None):
    """Return (smallest gap, blocking reason or '') of an approach path at lift ``lift``.

    ``other_points`` are the other arm's link points at lift 0; both arms ride on the lift.
    """
    arm = raised(chain, lift)
    shift = np.array([0.0, 0.0, lift])
    other_points = {n: p + shift for n, p in other_points.items()} if other_points else None
    smallest, reason = np.inf, ""
    for q in path:
        pts = arm_link_points(body, arm, q, FINGER_OPEN)
        c = arm_clearance(body, lift, pts, other_points, env, cap=0.05)
        smallest = min(smallest, c.smallest)
        if c.body < MIN_BODY:
            return smallest, f"{c.body_pair[0]}-{c.body_pair[1]}"
        if c.other_arm < MIN_OTHER:
            return smallest, f"{c.other_pair[0]}-{c.other_pair[1]}"
        if c.environment < MIN_ENV:
            return smallest, f"{c.environment_link}-room"
    return smallest, reason


def reach_target(cache: IKCache, body, z: float, j: int, other_points, env, prefer) -> Reach:
    """Return the first lift position (in ``prefer`` order of relative heights) that reaches height ``z`` at y index j."""
    base0 = cache.chain.base[2]
    blocked = "ik"
    for i in prefer:
        lift = z - base0 - cache.rel[i]
        if not LIFT_RANGE[0] <= lift <= LIFT_RANGE[1]:
            blocked = "lift" if blocked == "ik" else blocked
            continue
        path = cache.paths.get((i, j))
        if path is None:
            continue
        gap, reason = check_path(body, cache.chain, lift, path, other_points, env)
        if not reason:
            return Reach(True, float(lift), tuple(map(float, path[-1])), float(gap))
        blocked = reason
    return Reach(False, blocked_by=blocked)


def preference(cache: IKCache) -> list[int]:
    """Return relative-height indices sorted from the one solving the most y values outwards."""
    counts = np.array(
        [sum(cache.paths.get((i, j)) is not None for j in range(len(cache.ys))) for i in range(len(cache.rel))]
    )
    best = int(np.argmax(counts))
    return sorted((i for i in range(len(cache.rel)) if counts[i]), key=lambda i: abs(i - best))


def environment_tree(spec: ShelfSpec, stop_y: float, spacing: float = 0.01) -> cKDTree:
    """Return a tree of the room and bookcase surfaces around the arms, robot frame at the work pose."""
    boxes, _ = library_boxes(spec, reception=False)
    pose = work_pose(spec, stop_y)
    corners = to_world(np.array([[-1.5, -1.4, -0.05], [0.5, 1.4, 2.4]]), pose)
    pts = box_points(boxes, spacing, (corners.min(axis=0), corners.max(axis=0)))
    return cKDTree(to_robot(pts, pose))


def interval(ys, ok) -> tuple[float, float, float] | None:
    """Return (start, end, width) of the longest run of reachable y samples, or None."""
    best, run = None, []
    for y, o in zip(ys, ok):
        if o:
            run.append(y)
        if (not o or y == ys[-1]) and run:
            if best is None or run[-1] - run[0] > best[1] - best[0]:
                best = (run[0], run[-1])
            run = []
    if best is None:
        return None
    step = float(np.median(np.diff(ys))) if len(ys) > 1 else 0.0
    return float(best[0]), float(best[1]), float(best[1] - best[0] + step)


def rest_points(body, chains, arm: str, q=None):
    """Return ``arm``'s link points at lift 0 at joint angles ``q`` (default: rest)."""
    return arm_link_points(body, chains[arm], np.zeros(6) if q is None else q)


def other_arm(arm: str) -> str:
    return ARMS[1 - ARMS.index(arm)]
