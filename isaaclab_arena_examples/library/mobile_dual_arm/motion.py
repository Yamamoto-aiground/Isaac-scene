# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Joint-space motion segments of both arms and the lift, and grip planning at a bookcase.

All poses are in the robot frame at the work pose. Straight tool moves are dense IK samples seeded by the
previous sample (``Planner.line`` of the dual-arm cart); the lift moves only while the arms hold still, so a
segment is planned with the arm chains raised to its lift position.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field

from isaaclab_arena_examples.library.dual_arm.kinematics import ArmChain
from isaaclab_arena_examples.library.dual_arm.shelving_plan import Planner, PlanningError
from isaaclab_arena_examples.library.mobile_dual_arm.reach import (
    APPROACH,
    TOOLS,
    Tool,
    _approach_path,
    check_path,
    grip_x,
)
from isaaclab_arena_examples.library.mobile_dual_arm.robot import (
    ARMS,
    LIFT_RANGE,
    BodyPoints,
    arm_clearance,
    arm_link_points,
    raised,
)
from isaaclab_arena_examples.library.mobile_dual_arm.shelf import ShelfSpec

LIFT_SPEED = 0.10
"""Lift speed for planning [m/s] (the drive allows 0.15)."""
FINGER_SQUEEZE = 0.006
"""Commanded finger travel past the book faces [m]."""


@dataclass
class Segment:
    """One phase of the motion: per-arm joint waypoints sampled uniformly in time, fingers and lift."""

    name: str
    duration: float
    arms: dict[str, np.ndarray]
    """{arm: (N, 6) joint targets [rad]}."""
    fingers: dict[str, tuple[float, float]]
    """{arm: per-finger target at the start and end [m]}."""
    lift: tuple[float, float]
    """Lift target at the start and end [m]."""
    hold: float = 0.0
    """Seconds to hold the final targets after the motion."""
    notes: dict = field(default_factory=dict)

    def targets(self, t: float):
        """Return ({arm: q}, {arm: finger}, lift) at time ``t`` into the segment (smoothstep timing)."""
        a = min(1.0, max(0.0, t / self.duration)) if self.duration > 0 else 1.0
        s = a * a * (3 - 2 * a)

        def sample(path):
            if len(path) == 1:
                return path[0]
            u = s * (len(path) - 1)
            i = min(int(u), len(path) - 2)
            return path[i] + (path[i + 1] - path[i]) * (u - i)

        qs = {arm: sample(p) for arm, p in self.arms.items()}
        fs = {arm: f[0] + (f[1] - f[0]) * s for arm, f in self.fingers.items()}
        return qs, fs, self.lift[0] + (self.lift[1] - self.lift[0]) * s

    def end(self):
        return self.targets(self.duration)


class Plan:
    """Builds a list of segments, tracking the last targets of every arm, the fingers and the lift."""

    def __init__(self, q0: dict[str, np.ndarray] | None = None, lift: float = 0.0, fingers: dict | None = None):
        self.segments: list[Segment] = []
        self.q = {arm: np.zeros(6) if q0 is None else np.asarray(q0[arm], float) for arm in ARMS}
        self.f = {arm: (fingers or {}).get(arm, 0.0) for arm in ARMS}
        self.lift = float(lift)

    def add(self, name, duration, paths=None, fingers=None, lift=None, hold=0.0, **notes) -> Segment:
        """Append a segment; arms without a path hold their pose, fingers and lift default to holding."""
        paths = paths or {}
        arms = {arm: np.asarray(paths.get(arm, self.q[arm][None]), float) for arm in ARMS}
        fing = {arm: (self.f[arm], (fingers or {}).get(arm, self.f[arm])) for arm in ARMS}
        lift_end = self.lift if lift is None else float(lift)
        seg = Segment(name, float(duration), arms, fing, (self.lift, lift_end), hold, notes)
        self.segments.append(seg)
        self.q = {arm: arms[arm][-1].copy() for arm in ARMS}
        self.f = {arm: fing[arm][1] for arm in ARMS}
        self.lift = lift_end
        return seg

    def move_lift(self, lift, name="lift", hold=0.3):
        assert LIFT_RANGE[0] <= lift <= LIFT_RANGE[1], f"lift {lift:.3f} outside {LIFT_RANGE}"
        return self.add(name, max(0.8, abs(lift - self.lift) / LIFT_SPEED), lift=lift, hold=hold)

    def joint_move(self, arm, q, name, speed_deg=45.0, fingers=None, via=(), hold=0.0):
        """Move one arm in joint space through ``via`` waypoints to ``q`` at about ``speed_deg`` per second."""
        path = np.array([self.q[arm], *via, q], float)
        span = float(np.abs(np.diff(path, axis=0)).max(axis=1).sum())
        return self.add(name, max(0.6, np.degrees(span) / speed_deg), {arm: path}, fingers, hold=hold)

    def line(self, arm, path, name, speed=0.06, fingers=None, hold=0.0, length=None):
        """Move one arm along a solved straight tool path at about ``speed`` [m/s]."""
        return self.add(name, max(0.5, (length or 0.1) / speed), {arm: path}, fingers, hold=hold)

    @property
    def duration(self) -> float:
        return float(sum(s.duration + s.hold for s in self.segments))


@dataclass(frozen=True)
class Grip:
    """A solved grip at the bookcase: the lift position and the straight approach path of one arm."""

    arm: str
    tool: Tool
    lift: float
    target: np.ndarray
    """Grip TCP in the robot frame [m]."""
    path: np.ndarray
    """(K, 6) joints from the approach start (``APPROACH`` out) to the grip, at lift ``lift``."""
    clearance: float


def solve_grip(
    chain: ArmChain,
    body: BodyPoints,
    target_y: float,
    target_z: dict[str, float] | float,
    spec: ShelfSpec,
    other_points=None,
    env=None,
    tools=TOOLS,
    rel_preference=(0.30, 0.25, 0.35, 0.20, 0.40, 0.15, 0.45, 0.10, 0.50, 0.05, 0.55, 0.0),
    seeds=12,
    x: float | None = None,
    approach: float = APPROACH,
    direction=(1.0, 0.0, 0.0),
    validate=None,
) -> Grip:
    """Find a lift position and a clear straight approach to a grip TCP at the bookcase.

    Args:
        chain: Arm chain at lift 0.
        body: Robot collision points.
        target_y: Robot-frame y of the TCP [m].
        target_z: TCP height [m], or {tool name: height} to grip each tool at its own height.
        spec: Bookcase (for the grip depth).
        other_points: The other arm's link points at lift 0, or None.
        env: Room tree in the robot frame, or None.
        tools: Grips to try, in order.
        rel_preference: TCP heights above the lift-0 base to try, in order [m]; the lift follows from them.
        seeds: Random IK seeds.
        x: Grip TCP x (default: ``grip_x(spec)``).
        approach: Length of the straight approach [m].
        direction: Where the approach starts from the grip (default +X: out of the bookcase; +Z: from above).
        validate: Optional ``validate(grip)``; a grip it rejects is skipped (e.g. when the move after it fails).
    """
    rng = np.random.default_rng(1)
    random_seeds = [np.zeros(6)] + [rng.uniform(chain.lower, chain.upper) for _ in range(seeds)]
    x = grip_x(spec) if x is None else x
    reasons = []
    for tool in tools:
        z = target_z[tool.name] if isinstance(target_z, dict) else target_z
        for rel in rel_preference:
            lift = z - chain.base[2] - rel
            if not LIFT_RANGE[0] <= lift <= LIFT_RANGE[1]:
                continue
            samples = max(4, int(np.ceil(approach / 0.03)))
            path = _approach_path(
                chain, tool.rotation, x, target_y, chain.base[2] + rel, random_seeds, samples, approach, direction
            )
            if path is None:
                reasons.append(f"{tool.name} rel {rel}: ik")
                continue
            gap, reason = check_path(body, chain, lift, path, other_points, env)
            if reason:
                reasons.append(f"{tool.name} rel {rel}: {reason}")
                continue
            grip = Grip(chain.arm, tool, float(lift), np.array([x, target_y, z]), path, float(gap))
            if validate is None or validate(grip):
                return grip
            reasons.append(f"{tool.name} rel {rel}: rejected")
    raise PlanningError(f"{chain.arm}: no grip at y={target_y:.3f} z={z:.3f} ({'; '.join(reasons[:6])})")


def line_path(chain: ArmChain, lift: float, q_start, offset, step=0.005):
    """Return a straight tool path from ``q_start`` moved by ``offset`` (robot frame) at lift ``lift``."""
    arm = raised(chain, lift)
    p, r = arm.tcp_pose(q_start)
    return Planner(arm).line(q_start, p + np.asarray(offset, float), r, step=step)


def segment_clearance(body, chains, plan: Plan, env=None, samples: int = 6, skip_env=(), held=None):
    """Return per segment the smallest gaps of both arms to the body, the other arm and the room [mm].

    Args:
        body: Robot collision points.
        chains: {arm: chain at lift 0}.
        plan: The plan.
        env: Room tree in the robot frame, or None.
        samples: Poses checked per segment.
        skip_env: Segment names whose room gap is not judged (the fingers touch the books on purpose).
        held: Optional ``held(segment, arm, q, lift)`` returning extra robot-frame points carried by an arm.
    """
    out = []
    for seg in plan.segments:
        worst = dict(body=np.inf, other=np.inf, env=np.inf)
        pair = {}
        for t in np.linspace(0, seg.duration, samples):
            qs, fs, lift = seg.targets(t)
            pts = {arm: arm_link_points(body, raised(chains[arm], lift), qs[arm], fs[arm]) for arm in ARMS}
            for arm in ARMS:
                other = ARMS[1 - ARMS.index(arm)]
                c = arm_clearance(body, lift, pts[arm], pts[other], None if seg.name in skip_env else env, cap=0.1)
                for key, value, what in (
                    ("body", c.body, c.body_pair),
                    ("other", c.other_arm, c.other_pair),
                    ("env", c.environment, (c.environment_link, "room")),
                ):
                    if value < worst[key]:
                        worst[key], pair[key] = value, what
        out.append(
            dict(
                segment=seg.name,
                **{f"{k}_mm": None if not np.isfinite(v) else round(v * 1000, 1) for k, v in worst.items()},
                pairs={k: list(v) for k, v in pair.items()},
            )
        )
    return out


def waypoint_path(chain: ArmChain, lift: float, q_start, offset, spacing=0.02, max_step_deg=30.0, check_every=0.005):
    """Return a joint path moving the TCP by ``offset`` along a straight line, from IK waypoints ``spacing`` apart.

    For moves where the dense straight line (``line_path``) breaks near a singularity: each waypoint is solved
    from the previous one, the joints are interpolated between them, and the path is rejected when the
    interpolated TCP strays more than 15 mm from the line.

    Returns:
        (K, 6) joint path at lift ``lift``.
    """
    arm = raised(chain, lift)
    p0, r0 = arm.tcp_pose(q_start)
    offset = np.asarray(offset, float)
    n = max(2, int(np.ceil(np.linalg.norm(offset) / spacing)))
    path = [np.asarray(q_start, float)]
    rng = np.random.default_rng(2)
    for a in np.linspace(0, 1, n + 1)[1:]:
        target = p0 + a * offset
        seeds = [path[-1]] + [path[-1] + rng.normal(0, 0.3, 6) for _ in range(6)]
        q = arm.ik(target, r0, seeds)
        if q is None or np.degrees(np.abs(q - path[-1]).max()) > max_step_deg:
            raise PlanningError(f"{chain.arm}: waypoint move breaks at {a:.2f}")
        path.append(q)
    path = np.array(path)
    worst = 0.0
    for q0, q1 in zip(path, path[1:]):
        for u in np.linspace(0, 1, max(2, int(spacing / check_every)) + 1):
            p, _ = arm.tcp_pose(q0 + u * (q1 - q0))
            rel = p - p0
            along = np.dot(rel, offset) / np.dot(offset, offset)
            worst = max(worst, float(np.linalg.norm(rel - along * offset)))
    if worst > 0.015:
        raise PlanningError(f"{chain.arm}: waypoint move strays {worst * 1000:.0f} mm from the line")
    return path


# --- level-tool paths ------------------------------------------------------------------------------------------
# Joints 2 to 4 turn about parallel horizontal axes (+Y, -Y, -Y) and joint 5 about the tool's vertical: with
# joint 4 = joint 2 - joint 3 and joint 6 = 0 the tool stays level and only turns about the vertical, so a book
# held by its top stays upright. These constraints are linear, so straight lines between such configurations keep
# them too; paths are planned in (joint1, joint2, joint3, joint5, lift).
LEVEL_SCALE = np.array([1.0, 1.0, 1.0, 1.0, 3.0])
"""Weights of (j1, j2, j3, j5 [rad], lift [m]) in path distances: 1 m of lift counts as 3 rad."""


def level_config(q, lift) -> np.ndarray:
    """Return the level-tool configuration (j1, j2, j3, j5, lift) of joints ``q`` at lift ``lift``."""
    q = np.asarray(q, float)
    assert abs(q[1] - q[2] - q[3]) < 1e-2 and abs(q[5]) < 1e-2, f"tool not level at {np.degrees(q).round(1)}"
    return np.array([q[0], q[1], q[2], q[4], float(lift)])


def level_joints(x) -> tuple[np.ndarray, float]:
    """Return (joints, lift) of a level-tool configuration (j1, j2, j3, j5, lift)."""
    j1, j2, j3, j5, lift = map(float, x)
    return np.array([j1, j2, j3, j2 - j3, j5, 0.0]), lift


@dataclass
class LevelPathChecker:
    """Collision test of one arm (and what it holds) at level-tool configurations."""

    chain: ArmChain
    """The arm at lift 0."""
    body: BodyPoints
    other_points: dict
    """The other arm's link points at lift 0 (it rides on the lift too)."""
    static: object = None
    """cKDTree of robot-frame points fixed to the robot (a tray on a deck), or None."""
    held: np.ndarray | None = None
    """(N, 3) points carried by the hand, in the TCP frame, or None."""
    fingers: float = 0.0
    """Per-finger opening [m]."""
    min_body: float = 0.006
    min_gap: float = 0.012
    """Smallest gap of the held points to anything, and of the arm to the other arm and ``static`` [m]."""
    max_tcp_z: float = np.inf
    """Highest TCP (robot frame, the lift included): keeps a carried book from going up and down needlessly [m]."""
    checks: int = 0

    def clear(self, x) -> bool:
        """Return whether the level-tool configuration ``x`` keeps the arm and the held points clear."""
        q, lift = level_joints(x)
        c = self.chain
        if not (c.lower[3] <= q[3] <= c.upper[3] and LIFT_RANGE[0] <= lift <= LIFT_RANGE[1]):
            self.checks += 1
            return False
        return self.clear_q(q, lift)

    def clear_q(self, q, lift: float) -> bool:
        """Return whether joints ``q`` at lift ``lift`` keep the arm and the held points clear (any tool pose)."""
        from scipy.spatial import cKDTree

        self.checks += 1
        c = self.chain
        arm = raised(c, lift)
        if arm.tcp_pose(q)[0][2] > self.max_tcp_z:
            return False
        shift = np.array([0.0, 0.0, lift])
        pts = arm_link_points(self.body, arm, q, self.fingers)
        other = {n: p + shift for n, p in self.other_points.items()}
        cl = arm_clearance(self.body, lift, pts, other, self.static, cap=self.min_gap)
        if cl.body < self.min_body or cl.other_arm < self.min_gap or cl.environment < self.min_gap:
            return False
        if self.held is None:
            return True
        p, r = arm.tcp_pose(q)
        held = self.held @ r.T + p
        if held[:, 2].min() < 0.05:
            return False
        trees = [(self.body.trees["base"], held), (self.body.trees["lift"], held - shift)]
        if self.static is not None:
            trees.append((self.static, held))
        for tree, query in trees:
            if tree.query(query, distance_upper_bound=self.min_gap)[0].min() < self.min_gap:
                return False
        tree = cKDTree(held)
        # the hand's own upper links and the other arm (link5, link6 and the fingers hold it)
        near = [pts[f"{c.arm}_link{i}"] for i in (1, 2, 3, 4)] + list(other.values())
        return all(tree.query(p, distance_upper_bound=self.min_gap)[0].min() >= self.min_gap for p in near)

    def edge(self, a, b, step: float = 0.04) -> bool:
        """Return whether the straight line from ``a`` to ``b`` stays clear (checked every ``step``)."""
        n = int(np.ceil(np.abs((b - a) * LEVEL_SCALE).max() / step))
        return all(self.clear(a + (b - a) * u) for u in np.linspace(0, 1, max(n, 1) + 1)[1:])


def level_path(
    checker: LevelPathChecker,
    start,
    goals,
    iters: int = 6000,
    step: float = 0.25,
    seed: int = 0,
    fixed_lift: bool = False,
):
    """Return level-tool configurations from ``start`` to one of ``goals`` along clear straight lines (RRT-connect).

    Args:
        checker: Collision test.
        start: Start configuration (j1, j2, j3, j5, lift).
        goals: Goal configurations.
        iters: Tree extensions before giving up.
        step: Largest tree edge (weighted by ``LEVEL_SCALE``).
        seed: Random seed (the result is reproducible).
        fixed_lift: Keep the lift at the start's (goals at another lift are dropped).

    Returns:
        (K, 5) configurations, shortcut, from ``start`` to a goal.
    """
    c = checker.chain
    start = np.asarray(start, float)
    lo = np.array([c.lower[0], c.lower[1], c.lower[2], c.lower[4], LIFT_RANGE[0]])
    hi = np.array([c.upper[0], c.upper[1], c.upper[2], c.upper[4], LIFT_RANGE[1]])
    if fixed_lift:
        lo[4] = hi[4] = start[4]
        goals = [g for g in goals if abs(g[4] - start[4]) < 1e-6]
    rng = np.random.default_rng(seed)
    goals = [np.asarray(g, float) for g in goals if checker.clear(g)]
    if not checker.clear(start):
        raise PlanningError(f"{c.arm}: start of the level path is blocked")
    if not goals:
        raise PlanningError(f"{c.arm}: every goal of the level path is blocked")
    for g in goals:
        if checker.edge(start, g):
            return np.array([start, g])
    trees = [[(start, -1)], [(g, -1) for g in goals]]

    def extend(tree, x):
        i = int(np.argmin([np.linalg.norm((n[0] - x) * LEVEL_SCALE) for n in tree]))
        near = tree[i][0]
        dist = np.linalg.norm((x - near) * LEVEL_SCALE)
        new = x if dist <= step else near + (x - near) * step / dist
        if not checker.edge(near, new):
            return None, False
        tree.append((new, i))
        return len(tree) - 1, dist <= step

    def trace(tree, i):
        out = []
        while i >= 0:
            out.append(tree[i][0])
            i = tree[i][1]
        return out

    for it in range(iters):
        grow, other = trees[it % 2], trees[1 - it % 2]
        k, _ = extend(grow, rng.uniform(lo, hi))
        if k is None:
            continue
        while True:
            m, reached = extend(other, grow[k][0])
            if m is None or reached:
                break
        if m is None:
            continue
        a, b = (grow, k), (other, m)
        if grow is not trees[0]:
            a, b = b, a
        path = trace(*a)[::-1] + trace(*b)[1:]
        for _ in range(300):
            if len(path) < 3:
                break
            i, j = sorted(rng.choice(len(path), 2, replace=False))
            if j - i >= 2 and checker.edge(path[i], path[j]):
                path = path[: i + 1] + path[j:]
        return np.array(path)
    raise PlanningError(f"{c.arm}: no level path after {iters} tries")


def add_level_path(plan: Plan, arm: str, path, name: str, speed_deg=30.0, fingers=None, hold=0.0, end=None):
    """Append a level-tool path (from ``level_path``) as one segment per edge, the lift moving with the arm.

    Args:
        plan: The plan; the path starts at its current pose of ``arm``.
        arm: The arm.
        path: (K, 5) level-tool configurations.
        name: Segment name prefix (segments are ``name_0``, ``name_1``, ...).
        speed_deg: Joint speed [deg/s].
        fingers: Finger targets, as for ``Plan.add``.
        hold: Hold after the last segment [s].
        end: Exact joints to end at (the path's last configuration rounded to a level tool), or None.
    """
    for k, (a, b) in enumerate(zip(path[:-1], path[1:])):
        qa, qb, lift = plan.q[arm], *level_joints(b)
        assert np.abs(level_joints(a)[0] - qa).max() < 1e-2, "the level path does not start at the arm's pose"
        last = k == len(path) - 2
        if last and end is not None:
            assert np.abs(np.asarray(end) - qb).max() < 1e-2, "the level path does not end at ``end``"
            qb = np.asarray(end, float)
        span = max(np.degrees(np.abs(qb - qa).max()) / speed_deg, abs(lift - plan.lift) / LIFT_SPEED)
        plan.add(
            f"{name}_{k}", max(0.8, span), {arm: np.array([qa, qb])}, fingers, lift=lift, hold=hold if last else 0.0
        )
