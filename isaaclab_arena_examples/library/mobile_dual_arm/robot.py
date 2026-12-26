# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Kinematics and collision geometry of the two-wheeled dual-arm prototype (stl2usd ``dual_arm_2wheel``).

Robot frame: origin on the floor under the frame, +Z up, the arms reach towards -X and the wheels drive along
±Y. Both arms sit on the ``lift`` carriage, so an arm chain at lift height ``h`` is the rest chain raised by ``h``.
Link frames of stl2usd robots are world-aligned at rest, so link-frame points become robot-frame points by the
link's transform. Nothing here needs Isaac Sim; reading the USD needs ``pxr``.
"""

from __future__ import annotations

import numpy as np
import os
from dataclasses import dataclass, replace
from pathlib import Path
from scipy.spatial import cKDTree

from isaaclab_arena_examples.library.dual_arm.clearance import _densify, _voxel
from isaaclab_arena_examples.library.dual_arm.kinematics import ArmChain, load_arm

ROBOT_DIR = Path(os.environ.get("DUAL_ARM_2WHEEL_DIR", "~/stl2usd/out/dual_arm_2wheel")).expanduser()
"""stl2usd output folder of the robot."""
ROBOT_USD = ROBOT_DIR / "dual_arm_2wheel.usd"
ARMS = ("armA", "armB")
"""armA: RobStride B601-RS on the -Y side; armB: reBot B601-DM on the +Y side."""
LIFT_JOINT = "lift_joint"
LIFT_RANGE = (-0.81, 0.35)
"""Lift travel from the CAD pose [m], estimated from the rails and the frame (see robots/dual_arm_2wheel.json)."""
WHEEL_JOINTS = ("wheel_px_joint", "wheel_nx_joint")
"""Left (+X) and right (-X) drive wheels; a positive wheel rate drives the robot towards -Y."""
WHEEL_RADIUS = 0.085
TRACK = 0.5276
"""Distance between the wheel contact points [m]."""
AXLE = (0.0, -0.31)
"""Midpoint of the wheel axle in the robot frame (x, y): the robot turns in place about it, not its origin [m]."""
BODY_LINKS = ("base", "lift")
"""Links the arms must keep clear of (the frame with its mast and rails, and the lift carriage)."""


def arm_links(arm: str) -> list[str]:
    """Return the moving link names of one arm, from link1 to the fingers."""
    return [f"{arm}_link{i}" for i in range(1, 7)] + [f"{arm}_finger1", f"{arm}_finger2"]


def raised(chain: ArmChain, lift: float) -> ArmChain:
    """Return ``chain`` with its base raised by the lift position ``lift`` [m]."""
    return replace(chain, base=chain.base + np.array([0.0, 0.0, lift]))


def load_arms(robot_usd=ROBOT_USD) -> dict[str, ArmChain]:
    """Return {arm: chain at lift 0} for both arms."""
    return {arm: load_arm(str(robot_usd), arm) for arm in ARMS}


@dataclass
class BodyPoints:
    """Collision points of every link of the robot at rest.

    Points are in the link frame (relative to ``origins``); the sphere colliders of the wheels and caster
    wheels are sampled on their surfaces.
    """

    links: dict[str, np.ndarray]
    """{link name: (N, 3) points in the link frame} [m]."""
    origins: dict[str, np.ndarray]
    """{link name: link origin in the robot frame at rest} [m]."""
    trees: dict[str, cKDTree]
    """{link name: tree of the link points in the robot frame at rest}."""

    def at_rest(self, link: str) -> np.ndarray:
        """Return the robot-frame points of ``link`` at rest."""
        return self.links[link] + self.origins[link]

    def footprint(self, links=None, pad: float = 0.0) -> tuple[float, float, float, float]:
        """Return (x min, x max, y min, y max) of the given links (default: all but the arms) seen from above."""
        links = links or [n for n in self.links if not n.startswith("arm")]
        pts = np.vstack([self.at_rest(n) for n in links])
        lo, hi = pts[:, :2].min(axis=0) - pad, pts[:, :2].max(axis=0) + pad
        return float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])


def _sphere_points(center, radius, spacing) -> np.ndarray:
    n = max(64, int(4 * np.pi * radius**2 / spacing**2))
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    theta = np.pi * (1 + 5**0.5) * k
    unit = np.column_stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)])
    return np.asarray(center) + radius * unit


def load_body(robot_usd=ROBOT_USD, spacing: float = 0.01) -> BodyPoints:
    """Read the collision hulls (and collision spheres) of every link of the robot USD.

    Args:
        robot_usd: Path of ``dual_arm_2wheel.usd``.
        spacing: Point spacing along hull edges [m].
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(robot_usd))
    root = stage.GetDefaultPrim()
    time = Usd.TimeCode.Default()
    links, origins = {}, {}
    for prim in root.GetChildren():
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        pts = []
        for p in Usd.PrimRange(prim):
            if not p.HasAPI(UsdPhysics.CollisionAPI):
                continue
            xf = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(time)).T
            if p.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(p)
                local = np.array(mesh.GetPointsAttr().Get(), float)
                faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
                pts.append(_densify(local @ xf[:3, :3].T + xf[:3, 3], faces, spacing))
            elif p.IsA(UsdGeom.Sphere):
                radius = UsdGeom.Sphere(p).GetRadiusAttr().Get() * np.linalg.norm(xf[:3, 0])
                pts.append(_sphere_points(xf[:3, 3], radius, spacing))
        if not pts:
            continue
        origin = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time).ExtractTranslation())
        links[prim.GetName()] = _voxel(np.vstack(pts), spacing / 2) - origin
        origins[prim.GetName()] = origin
    assert all(n in links for n in BODY_LINKS), f"{robot_usd} has no {BODY_LINKS} links"
    trees = {n: cKDTree(links[n] + origins[n]) for n in links}
    return BodyPoints(links, origins, trees)


def arm_link_points(body: BodyPoints, chain: ArmChain, q, fingers: float = 0.0) -> dict[str, np.ndarray]:
    """Return {link name: robot-frame points} of one arm at joint angles ``q``.

    Args:
        body: Robot collision points.
        chain: The arm chain at the current lift position (see ``raised``).
        q: Arm joint angles [rad].
        fingers: Per-finger opening [m].
    """
    frames = chain.frames(q)
    out = {}
    for i, joint in enumerate(chain.joints):
        name = joint.name.replace("joint", "link")
        t = frames[i]
        out[name] = body.links[name] @ t[:3, :3].T + t[:3, 3]
    t6 = frames[-1]
    origin = t6[:3, :3] @ chain.finger_origin + t6[:3, 3]
    for k, sign in ((1, -1.0), (2, 1.0)):
        name = f"{chain.arm}_finger{k}"
        out[name] = (body.links[name] + chain.finger_axis * sign * fingers) @ t6[:3, :3].T + origin
    return out


@dataclass(frozen=True)
class Clearance:
    """Smallest distances of one arm to the rest of the robot and the surroundings [m]."""

    body: float
    """To the frame (mast, rails, decks) and the lift carriage."""
    body_pair: tuple[str, str]
    """(arm link, body link) of the smallest body distance."""
    other_arm: float
    """To the other arm."""
    other_pair: tuple[str, str]
    environment: float
    """To the static surroundings (np.inf without them)."""
    environment_link: str

    @property
    def smallest(self) -> float:
        return min(self.body, self.other_arm, self.environment)


def arm_clearance(
    body: BodyPoints,
    lift: float,
    points: dict[str, np.ndarray],
    other: dict[str, np.ndarray] | None = None,
    environment: cKDTree | None = None,
    cap: float = np.inf,
) -> Clearance:
    """Return the clearance of one arm's link points (``arm_link_points``) at lift position ``lift``.

    The arm's link1 sits on the lift carriage and is not checked against it.

    Args:
        body: Robot collision points.
        lift: Lift position [m].
        points: {link: robot-frame points} of the arm.
        other: The other arm's link points, or None.
        environment: Tree of static surroundings in the robot frame, or None.
        cap: Distances beyond this are reported as inf (much faster queries when only near contacts matter).
    """
    shift = np.array([0.0, 0.0, lift])
    best_body, pair = np.inf, ("", "")
    for name, pts in points.items():
        for link in BODY_LINKS:
            if link == "lift" and name.endswith("_link1"):
                continue
            query = pts - shift if link == "lift" else pts
            d = float(body.trees[link].query(query, k=1, distance_upper_bound=cap)[0].min())
            if d < best_body:
                best_body, pair = d, (name, link)
    best_other, other_pair = np.inf, ("", "")
    if other:
        trees = {n: cKDTree(p) for n, p in other.items()}
        for name, pts in points.items():
            for o, tree in trees.items():
                d = float(tree.query(pts, k=1, distance_upper_bound=min(cap, best_other))[0].min())
                if d < best_other:
                    best_other, other_pair = d, (name, o)
    best_env, env_link = np.inf, ""
    if environment is not None:
        for name, pts in points.items():
            d = float(environment.query(pts, k=1, distance_upper_bound=cap)[0].min())
            if d < best_env:
                best_env, env_link = d, name
    return Clearance(best_body, pair, best_other, other_pair, best_env, env_link)


def wheel_rates(v: float, omega: float) -> tuple[float, float]:
    """Return (``wheel_px``, ``wheel_nx``) joint rates [rad/s] for a body speed along +Y and a yaw rate.

    Args:
        v: Speed along the robot's +Y [m/s].
        omega: Yaw rate about +Z [rad/s].
    """
    # wheel_px sits at +X: a yaw rate +omega moves its contact point along +Y by omega * track / 2
    left = -(v + omega * TRACK / 2) / WHEEL_RADIUS
    right = -(v - omega * TRACK / 2) / WHEEL_RADIUS
    return left, right
