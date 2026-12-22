# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Estimate clearances between the arms, the held book and the fixed cart from the robot's collision hulls.

Distances are between hull vertex clouds densified along hull edges, so they are slightly conservative
for flat faces; they are a planning aid, not a replacement for the physics contacts.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from scipy.spatial import cKDTree

from isaaclab_arena_examples.library.dual_arm.kinematics import ArmChain


def _densify(points: np.ndarray, faces: np.ndarray, spacing: float) -> np.ndarray:
    out = [points]
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    for a, b in edges:
        n = int(np.linalg.norm(points[b] - points[a]) / spacing)
        if n > 1:
            out.append(points[a] + np.outer(np.linspace(0, 1, n + 1)[1:-1], points[b] - points[a]))
    return np.vstack(out)


def _voxel(points: np.ndarray, size: float) -> np.ndarray:
    """Keep one point per cubic cell of ``size``."""
    _, keep = np.unique(np.floor(points / size).astype(np.int64), axis=0, return_index=True)
    return points[np.sort(keep)]


@dataclass
class RobotHulls:
    """Collision points of every link (in the link frame) and of the fixed surroundings (robot frame).

    ``cart`` holds the fixed cart and, after :func:`add_boxes`, the static room furniture.
    """

    links: dict[str, np.ndarray]
    cart: np.ndarray
    cart_tree: cKDTree
    box: tuple = ((-0.6, -0.8, 0.6), (0.6, 0.4, 1.8))


def load_hulls(robot_usd: str, spacing: float = 0.01, cart_box=((-0.6, -0.8, 0.6), (0.6, 0.4, 1.8))) -> RobotHulls:
    """Read collision hull points of the links (link frame) and the cart (robot frame).

    Args:
        robot_usd: Path of the stl2usd robot USD.
        spacing: Point spacing along hull edges [m].
        cart_box: Only cart points inside this (min, max) box are kept, around the arms' workspace.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(robot_usd))
    root = stage.GetDefaultPrim()
    links, cart = {}, []
    for prim in root.GetChildren():
        pts = []
        for p in Usd.PrimRange(prim):
            if p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI):
                mesh = UsdGeom.Mesh(p)
                local = np.array(mesh.GetPointsAttr().Get(), float)
                faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
                xf = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
                world = local @ xf[:3, :3].T + xf[:3, 3]
                pts.append(_densify(world, faces, spacing))
        if not pts:
            continue
        pts = _voxel(np.vstack(pts), spacing / 2)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            origin = np.array(
                UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
            )
            links[prim.GetName()] = pts - origin  # link frames are world-aligned at rest
        else:
            cart.append(pts)
    cart_pts = np.vstack(cart)
    lo, hi = np.asarray(cart_box[0]), np.asarray(cart_box[1])
    cart_pts = cart_pts[np.all((cart_pts >= lo) & (cart_pts <= hi), axis=1)]
    return RobotHulls(links, cart_pts, cKDTree(cart_pts), cart_box)


def box_surface(lo, hi, spacing: float) -> np.ndarray:
    """Surface points of an axis-aligned box from corner ``lo`` to ``hi``."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    axes = [np.linspace(a, b, max(2, int(np.ceil((b - a) / spacing)) + 1)) for a, b in zip(lo, hi)]
    out = []
    for k in range(3):
        for v in (lo[k], hi[k]):
            grid = np.meshgrid(*[axes[i] if i != k else np.array([v]) for i in range(3)], indexing="ij")
            out.append(np.stack(grid, -1).reshape(-1, 3))
    return np.unique(np.vstack(out), axis=0)


def add_boxes(hulls: RobotHulls, boxes, spacing: float = 0.01) -> RobotHulls:
    """Return ``hulls`` with static boxes ((size, centre) pairs) added to the fixed surroundings.

    Boxes are clipped to the workspace box of ``hulls`` first, so a clipped face can add points on the
    workspace boundary, away from the arms.
    """
    lo_ws, hi_ws = np.asarray(hulls.box[0]), np.asarray(hulls.box[1])
    pts = [hulls.cart]
    for size, centre in boxes:
        half = np.asarray(size, float) / 2
        lo = np.maximum(np.asarray(centre) - half, lo_ws)
        hi = np.minimum(np.asarray(centre) + half, hi_ws)
        if np.all(hi > lo):
            pts.append(box_surface(lo, hi, spacing))
    cart = np.vstack(pts)
    return RobotHulls(hulls.links, cart, cKDTree(cart), hulls.box)


def arm_points(hulls: RobotHulls, arm: ArmChain, q, fingers: float = 0.0, held: np.ndarray | None = None):
    """Return {link name: world points} of one arm at joint angles ``q`` (fingers opened by ``fingers``).

    ``held`` are extra points in the TCP frame (a held book) reported as ``<arm>_book``.
    """
    frames = arm.frames(q)
    out = {}
    for i, joint in enumerate(arm.joints):
        child = joint.name.replace("joint", "link")
        t = frames[i]
        out[child] = hulls.links[child] @ t[:3, :3].T + t[:3, 3]
    t6 = frames[-1]
    for k, sign in ((1, -1.0), (2, 1.0)):
        name = f"{arm.arm}_finger{k}"
        if name in hulls.links:
            offset = arm.finger_axis * sign * fingers
            # finger frames sit at the finger joint, which is on link6; link-frame points are relative to it
            origin = t6[:3, :3] @ arm.finger_origin + t6[:3, 3]
            out[name] = (hulls.links[name] + offset) @ t6[:3, :3].T + origin
    if held is not None:
        p, r = arm.tcp_pose(q)
        out[f"{arm.arm}_book"] = held @ r.T + p
    return out


def min_distance(a: dict, b, exclude=()) -> tuple[float, str, str]:
    """Return the smallest distance between two point sets ({name: points} or a cKDTree)."""
    best = (np.inf, "", "")
    if isinstance(b, cKDTree):
        for name, pts in a.items():
            if name in exclude:
                continue
            d = float(b.query(pts, k=1)[0].min())
            if d < best[0]:
                best = (d, name, "cart")
        return best
    trees = {n: p if isinstance(p, cKDTree) else cKDTree(p) for n, p in b.items() if n not in exclude}
    for name, pts in a.items():
        if name in exclude:
            continue
        for other, tree in trees.items():
            d = float(tree.query(pts, k=1)[0].min())
            if d < best[0]:
                best = (d, name, other)
    return best


def book_points(length: float, thickness: float, height: float, spacing: float = 0.01) -> np.ndarray:
    """Surface points of a box centred at the origin with the given extents."""
    axes = [np.linspace(-s / 2, s / 2, max(2, int(s / spacing) + 1)) for s in (length, thickness, height)]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    half = np.array([length, thickness, height]) / 2
    on_face = np.any(np.isclose(np.abs(g), half), axis=1)
    return g[on_face]
