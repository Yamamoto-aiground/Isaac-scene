# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Spawn the library room, the working bookcase with its books and the two-wheeled robot in Isaac Lab.

Call inside a running Isaac Sim app (``SimulationAppContext``) before ``sim.reset()``.
"""

from __future__ import annotations

import numpy as np

from isaaclab_arena_examples.library.mobile_dual_arm.robot import ROBOT_USD
from isaaclab_arena_examples.library.mobile_dual_arm.shelf import Book

BOOK_DENSITY = 600.0
"""Book density [kg/m^3] (a 30 x 180 x 220 mm book weighs 0.7 kg)."""


def make_sim(dt: float):
    """Create the CPU PhysX simulation context with the room lighting."""
    from scipy.spatial.transform import Rotation

    import isaaclab.sim as sim_utils
    from isaaclab_physx.physics.physx_manager_cfg import PhysxCfg

    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(
            dt=dt, device="cpu", use_fabric=False, physics=PhysxCfg(solve_articulation_contact_last=True)
        )
    )
    light = sim_utils.DomeLightCfg(intensity=900.0, color=(1.0, 0.97, 0.92))
    light.func("/World/Light/Dome", light)
    sun = sim_utils.DistantLightCfg(intensity=1800.0, angle=2.0)
    sun_rot = Rotation.from_euler("xyz", (-35, 25, 30), degrees=True).as_quat()  # (x, y, z, w)
    sun.func("/World/Light/Sun", sun, orientation=tuple(float(v) for v in sun_rot))
    return sim


def _cuboid(sim_utils, size, color, collision=True, mass=None, friction=(0.5, 0.4)):
    return sim_utils.CuboidCfg(
        size=tuple(float(s) for s in size),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0) if collision else None,
        rigid_props=(
            sim_utils.RigidBodyPropertiesCfg(solver_position_iteration_count=32, solver_velocity_iteration_count=8)
            if mass
            else None
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=mass) if mass else None,
        physics_material=(
            sim_utils.RigidBodyMaterialCfg(static_friction=friction[0], dynamic_friction=friction[1], restitution=0.0)
            if collision
            else None
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(color), roughness=0.75),
    )


def spawn_boxes(boxes, root: str = "/World/Library") -> int:
    """Spawn static (name, size, centre, colour, collision) boxes under ``root``; return how many."""
    import isaaclab.sim as sim_utils

    for name, size, centre, color, collision in boxes:
        cfg = _cuboid(sim_utils, size, color, collision)
        cfg.func(f"{root}/{name}", cfg, translation=tuple(float(c) for c in centre))
    return len(boxes)


def spawn_books(books: list[Book], dynamic: set[str], friction=(0.5, 0.4), spawn_static: bool = True):
    """Spawn the books; the ``dynamic`` ones are rigid bodies.

    Args:
        books: Books to place.
        dynamic: Names of the books that move (the rest are static colliders).
        friction: Book (static, dynamic) friction.
        spawn_static: Spawn the static books (False when only the configs are needed for a replay).

    Returns:
        {name: RigidObjectCfg} of the dynamic books (``RigidObject(cfg)`` spawns them).
    """
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg

    cfgs = {}
    for b in books:
        if b.name in dynamic:
            mass = BOOK_DENSITY * float(np.prod(b.size))
            cfgs[b.name] = RigidObjectCfg(
                prim_path=f"/World/Books/{b.name}",
                spawn=_cuboid(sim_utils, b.size, b.color, mass=mass, friction=friction),
                init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(float(c) for c in b.center)),
            )
        elif spawn_static:
            cfg = _cuboid(sim_utils, b.size, b.color, friction=friction)
            cfg.func(f"/World/StaticBooks/{b.name}", cfg, translation=tuple(float(c) for c in b.center))
    return cfgs


def yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    """Return the (x, y, z, w) quaternion of a rotation about +Z."""
    return (0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2)))


def robot_articulation(pose, joint_pos: dict | None = None, robot_usd=ROBOT_USD, prim_path: str = "/World/Robot"):
    """Return the robot Articulation standing on the floor at pose (x, y, yaw), with the USD drive gains.

    Args:
        pose: Robot pose (x, y, yaw) [m, rad].
        joint_pos: Initial joint positions by name regex (default all zero).
        robot_usd: Robot USD.
        prim_path: Prim path.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg

    return Articulation(
        ArticulationCfg(
            prim_path=prim_path,
            spawn=sim_utils.UsdFileCfg(usd_path=str(robot_usd)),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(float(pose[0]), float(pose[1]), 0.002), rot=yaw_quat(pose[2]), joint_pos=joint_pos or {".*": 0.0}
            ),
            actuators={"all": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=None, damping=None)},
        )
    )
