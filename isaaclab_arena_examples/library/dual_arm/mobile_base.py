# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Drive the dual-arm book cart from the library's reception counter to the working shelf.

The stl2usd robot is fixed to the world at ``base_link`` and its cart (``/cart``: frame, shelves and bins) is a
static collider. ``add_mobile_base`` makes the cart a link of the articulation and puts three driven joints
(x, y and yaw over the floor) between the world and ``base_link``, so the whole cart slides along the route;
the casters do not turn. The route ends at the origin, where the shelving plans start, so the arm plans are
unchanged. Everything except ``add_mobile_base`` runs without Isaac Sim.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass

BASE_JOINTS = ("base_x", "base_y", "base_yaw")
"""Driven joints of the cart over the floor: x and y [m] and yaw [rad] of the robot frame in the world."""
FOOTPRINT = (-0.458, 0.458, -0.557, 0.458)
"""Robot outline seen from above with the arms at rest, robot frame (x min, x max, y min, y max) [m]."""
START_POSE = (-2.0, 1.45, -np.pi / 2)
"""Cart at the reception counter, facing it (x, y, yaw) [m, rad]."""
AISLE_Y = 1.45
"""The cart drives along the aisle runner at this y to the working shelf [m]."""

RECEPTION_COLOR = (0.70, 0.56, 0.40)
RECEPTION_TOP = (0.90, 0.88, 0.84)
RECEPTION_ACCENT = (0.18, 0.42, 0.58)


def reception_boxes():
    """Return the reception counter as (name, size, centre, color, collision) boxes in the world frame [m]."""
    x, y = -3.25, AISLE_Y
    return [
        ("ReceptionCounter", (0.60, 1.40, 0.93), (x, y, 0.465), RECEPTION_COLOR, True),
        ("ReceptionTop", (0.70, 1.50, 0.04), (x + 0.02, y, 0.95), RECEPTION_TOP, True),
        ("ReceptionBand", (0.01, 1.40, 0.10), (x + 0.305, y, 0.75), RECEPTION_ACCENT, False),
        ("ReceptionMonitor", (0.04, 0.42, 0.27), (x - 0.12, y - 0.30, 1.155), (0.07, 0.07, 0.08), True),
        ("ReceptionMonitorStand", (0.12, 0.12, 0.03), (x - 0.15, y - 0.30, 0.985), (0.07, 0.07, 0.08), True),
        ("ReceptionReturnBox", (0.36, 0.46, 0.24), (x - 0.05, y + 0.38, 1.09), RECEPTION_ACCENT, True),
        ("ReceptionSign", (0.03, 0.80, 0.24), (x - 0.20, y, 2.05), RECEPTION_ACCENT, False),
        ("ReceptionSignPole0", (0.02, 0.02, 0.62), (x - 0.20, y - 0.30, 1.62), (0.3, 0.3, 0.32), False),
        ("ReceptionSignPole1", (0.02, 0.02, 0.62), (x - 0.20, y + 0.30, 1.62), (0.3, 0.3, 0.32), False),
        ("ReceptionChair", (0.45, 0.45, 0.48), (x - 0.62, y + 0.10, 0.24), (0.25, 0.27, 0.30), True),
    ]


def base_transform(pose) -> np.ndarray:
    """Return the 4x4 world transform of the robot frame for a cart pose (x, y, yaw)."""
    x, y, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    transform = np.eye(4)
    transform[:2, :2] = [[c, -s], [s, c]]
    transform[:2, 3] = x, y
    return transform


@dataclass(frozen=True)
class Leg:
    """One straight drive or turn in place of the cart with a minimum-jerk profile."""

    name: str
    start: tuple[float, float, float]
    """Cart pose (x, y, yaw) at the start [m, rad]."""
    end: tuple[float, float, float]
    """Cart pose at the end."""
    duration: float
    """Seconds."""

    def state(self, t: float):
        """Return the cart pose and velocity (x, y, yaw and their rates) at ``t`` seconds into the leg."""
        start, end = np.asarray(self.start), np.asarray(self.end)
        if self.duration <= 0:
            return end, np.zeros(3)
        a = min(1.0, max(0.0, t / self.duration))
        s = a**3 * (10 - 15 * a + 6 * a * a)
        ds = 30 * a * a * (1 - a) ** 2 / self.duration
        return start + (end - start) * s, (end - start) * ds


def _duration(distance: float, speed: float, accel: float) -> float:
    """Return the minimum-jerk duration that keeps the peak speed and acceleration within the limits."""
    distance = abs(distance)
    return max(1.875 * distance / speed, np.sqrt(5.774 * distance / accel)) if distance > 0 else 0.0


def plan_route(
    start=START_POSE,
    aisle_y: float = AISLE_Y,
    *,
    speed: float = 0.35,
    accel: float = 0.25,
    turn_rate: float = np.radians(45),
    turn_accel: float = np.radians(60),
    wait: float = 1.5,
) -> list[Leg]:
    """Plan the drive from the reception counter to the working shelf (the origin, facing -Y).

    The cart turns away from the counter, drives along the aisle to the shelf, turns to face it and drives up to
    it. Turns happen in place in the open aisle.

    Args:
        start: Cart pose (x, y, yaw) at the counter; y must be on the aisle.
        aisle_y: y of the aisle drive.
        speed: Peak drive speed [m/s].
        accel: Peak drive acceleration [m/s^2].
        turn_rate: Peak turn rate [rad/s].
        turn_accel: Peak turn acceleration [rad/s^2].
        wait: Seconds standing still at the counter and after arriving.

    Returns:
        The legs in order.
    """
    x0, y0, yaw0 = start
    assert abs(y0 - aisle_y) < 1e-9, "the cart starts on the aisle"
    poses = [
        ("wait_at_reception", (x0, y0, yaw0)),
        ("turn_from_reception", (x0, y0, np.pi / 2)),
        ("drive_along_aisle", (0.0, aisle_y, np.pi / 2)),
        ("turn_to_shelf", (0.0, aisle_y, 0.0)),
        ("approach_shelf", (0.0, 0.0, 0.0)),
        ("arrive", (0.0, 0.0, 0.0)),
    ]
    legs, previous = [], (x0, y0, yaw0)
    for name, pose in poses:
        if name in ("wait_at_reception", "arrive"):
            duration = wait
        else:
            distance = np.hypot(pose[0] - previous[0], pose[1] - previous[1])
            turn = pose[2] - previous[2]
            duration = max(_duration(distance, speed, accel), _duration(turn, turn_rate, turn_accel))
        legs.append(Leg(name, tuple(map(float, previous)), tuple(map(float, pose)), float(duration)))
        previous = pose
    return legs


def route_duration(legs) -> float:
    """Return the total seconds of a route."""
    return float(sum(leg.duration for leg in legs))


def route_state(legs, t: float):
    """Return (pose, velocity, leg name) of a route at ``t`` seconds from its start."""
    for leg in legs:
        if t <= leg.duration:
            pose, vel = leg.state(t)
            return pose, vel, leg.name
        t -= leg.duration
    pose, _ = legs[-1].state(legs[-1].duration)
    return pose, np.zeros(3), legs[-1].name


def footprint(pose) -> np.ndarray:
    """Return the (4, 2) corners of the robot outline seen from above at a cart pose."""
    x0, x1, y0, y1 = FOOTPRINT
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    transform = base_transform(pose)
    return corners @ transform[:2, :2].T + transform[:2, 3]


def _polygon_distance(p, q) -> float:
    """Return the distance between two convex polygons (0 when they overlap)."""

    def axes(poly):
        edges = np.roll(poly, -1, axis=0) - poly
        return np.stack([-edges[:, 1], edges[:, 0]], axis=1)

    separated = False
    for axis in np.concatenate([axes(p), axes(q)]):
        a, b = p @ axis, q @ axis
        if a.max() < b.min() or b.max() < a.min():
            separated = True
            break
    if not separated:
        return 0.0

    def point_segment(point, a, b):
        ab = b - a
        u = np.clip(np.dot(point - a, ab) / np.dot(ab, ab), 0.0, 1.0)
        return np.linalg.norm(point - (a + u * ab))

    best = np.inf
    for poly, other in ((p, q), (q, p)):
        for point in poly:
            for i in range(len(other)):
                best = min(best, point_segment(point, other[i], other[(i + 1) % len(other)]))
    return float(best)


def route_clearance(legs, boxes, *, step: float = 0.05, final_leg: str = "approach_shelf"):
    """Return the smallest gap between the robot outline and the furniture along the route, seen from above.

    The last leg drives up to the working shelf, which the arms stop just short of by design, so only its first
    half is checked here.

    Args:
        legs: Route legs.
        boxes: (name, size, centre, color, collision) boxes in the world frame; only colliding boxes standing
            on the floor count.
        step: Sampling interval [s].
        final_leg: Name of the leg checked over its first half only.

    Returns:
        Dict with the gap [m], the leg and the box where it occurs.
    """
    rects = []
    for name, size, centre, _, collision in boxes:
        if not collision or centre[2] + size[2] / 2 < 0.02:
            continue
        hx, hy = size[0] / 2, size[1] / 2
        cx, cy = centre[0], centre[1]
        rects.append((name, np.array([[cx - hx, cy - hy], [cx + hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy]])))
    reach = np.hypot(*np.abs(np.reshape(FOOTPRINT, (2, 2))).max(axis=1))
    best = dict(gap_m=np.inf, leg=None, box=None)
    for leg in legs:
        end = leg.duration / 2 if leg.name == final_leg else leg.duration
        for t in np.arange(0.0, end + 1e-9, step):
            pose = leg.state(t)[0]
            outline = footprint(pose)
            for name, rect in rects:
                # skip boxes whose bounding circle is farther away than the closest gap so far
                centre, radius = rect.mean(axis=0), np.linalg.norm(rect[0] - rect.mean(axis=0))
                if np.linalg.norm(centre - pose[:2]) - radius - reach > best["gap_m"]:
                    continue
                gap = _polygon_distance(outline, rect)
                if gap < best["gap_m"]:
                    best = dict(gap_m=gap, leg=leg.name, box=name)
    return best


def add_mobile_base(stage, robot_path: str, *, cart_mass: float = 30.0, carriage_mass: float = 1.0):
    """Let the cart of the robot at ``robot_path`` slide over the floor on driven joints (``BASE_JOINTS``).

    Adds three carriage bodies and the x, y and yaw joints between the world and ``base_link`` and makes the
    static ``cart`` a rigid body welded to ``base_link``. Call before the simulation starts; the drive gains
    come from the actuator configuration.

    Args:
        stage: USD stage with the robot spawned at ``robot_path`` at the origin.
        robot_path: Robot prim path (the articulation root).
        cart_mass: Mass of the cart frame [kg].
        carriage_mass: Mass of each massless-in-reality carriage body between the joints [kg].
    """
    from pxr import Gf, UsdGeom, UsdPhysics

    def body(path, mass, inertia, com=(0.0, 0.0, 0.0)):
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        mass_api = UsdPhysics.MassAPI.Apply(prim)
        mass_api.CreateMassAttr(float(mass))
        mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, inertia)))
        mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com)))
        return prim.GetPath()

    def origin_in(path):
        """Return the world origin in the body frame of ``path`` (the joints sit at the robot origin)."""
        world = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)
        return Gf.Vec3f(world.GetInverse().Transform(Gf.Vec3d(0, 0, 0)))

    def joint(schema, name, body0, body1, axis=None, drive=None):
        j = schema.Define(stage, f"{robot_path}/joints/{name}")
        j.CreateBody0Rel().SetTargets([body0])
        j.CreateBody1Rel().SetTargets([body1])
        j.CreateLocalPos0Attr(origin_in(body0))
        j.CreateLocalPos1Attr(origin_in(body1))
        j.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
        j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
        if axis:
            j.CreateAxisAttr(axis)
        if drive:
            UsdPhysics.DriveAPI.Apply(j.GetPrim(), drive).CreateTypeAttr("force")
        return j

    inertia = (0.01, 0.01, 0.01)
    carriages = [body(f"{robot_path}/mobile_{n}", carriage_mass, inertia) for n in ("x", "y", "yaw")]
    base_link = stage.GetPrimAtPath(f"{robot_path}/base_link").GetPath()
    cart = body(
        f"{robot_path}/cart",
        cart_mass,
        (cart_mass * (0.92**2 + 1.6**2) / 12, cart_mass * (0.92**2 + 1.6**2) / 12, cart_mass * 2 * 0.92**2 / 12),
        com=(0.0, 0.0, 0.6),
    )
    root = UsdPhysics.Joint(stage.GetPrimAtPath(f"{robot_path}/joints/root_joint"))
    assert root, f"no root_joint under {robot_path}/joints"
    root.GetBody1Rel().SetTargets([carriages[0]])
    root.GetLocalPos1Attr().Set(origin_in(carriages[0]))
    joint(UsdPhysics.PrismaticJoint, "base_x", carriages[0], carriages[1], "X", "linear")
    joint(UsdPhysics.PrismaticJoint, "base_y", carriages[1], carriages[2], "Y", "linear")
    joint(UsdPhysics.RevoluteJoint, "base_yaw", carriages[2], base_link, "Z", "angular")
    joint(UsdPhysics.FixedJoint, "cart_joint", base_link, cart)
